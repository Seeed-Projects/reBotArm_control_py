"""B601 offline pose check. Angles are entered by the caller. No transport is opened."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pinocchio as pin

from ..controllers import RebotArmEndPose
from ..controllers.b601 import feedback_bounds
from ..dynamics import Compensation
from ..kinematics import _resolve_urdf
from ..trajectory import MotionLimits
from ..trajectory.collision import CollisionChecker
from .plant import SimulatedArm, SimulationOptions
from .scenarios import fk


def check_pose(arm, start_deg, *, mode=None, delta_mm=None, target_deg=None,
               identified_urdf=None, identified_npz=None, payload_kg=0., speed=.25):
    """Try one user-specified request with the nominal plant and an optional controller fit.

    Strict joint limits apply even to the initial position. The command line
    deliberately accepts no device, CAN, serial or enable option.
    """
    if delta_mm is not None and target_deg is not None:
        raise ValueError("Choose one target")
    q0 = np.deg2rad(start_deg)
    sim = SimulatedArm(arm, q0, options=SimulationOptions(payload_kg=payload_kg))
    guard = CollisionChecker(sim.urdf_path)
    guard.validate(q0)
    feedback_low, feedback_high = feedback_bounds(sim.model, arm)
    mode = sim.arm_control_mode if mode is None else mode
    compensation = Compensation(payload_kg=payload_kg) if mode == "mit" else None
    ctrl = RebotArmEndPose(sim, arm_control_mode=mode, identified_urdf=identified_urdf,
                            identified_npz=identified_npz, compensation=compensation,
                            limits=MotionLimits(velocity=speed, acceleration=.8, jerk=5.))
    data = sim.model.createData()
    tcp = sim.model.getFrameId(sim.end_effector_frame)

    def pose(q):
        return fk(sim.model, data, tcp, q)

    initial = pose(q0)
    target = initial.copy()
    if target_deg is not None:
        goal = np.deg2rad(target_deg)
        guard.validate(goal)
        target = pose(goal)
    elif delta_mm is not None:
        delta = np.asarray(delta_mm, float)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError("Expected XYZ displacement in mm")
        target.translation += delta * .001

    peak_tau, peak_v = np.zeros(6), np.zeros(6)
    peak_excess = np.zeros(6)
    boundary_ticks = 0
    peak_error = saturation = 0
    resting = 0
    arrived = None
    ctrl.start()
    try:
        for tick in range(round(30. * sim.rate)):
            if tick == round(.5 * sim.rate):
                if target_deg is not None:
                    accepted = ctrl.follow_joint_trajectory([goal])
                elif delta_mm is not None:
                    accepted = ctrl.move_linear_pose(*target.translation)
                else:
                    accepted = True
                if not accepted:
                    raise ValueError(ctrl.last_error)
            sim.step()
            if not sim.control_loop_active:
                raise RuntimeError(ctrl.last_error)
            guard.validate(sim.reference)
            # A simulated soft joint stop may deflect slightly even while
            # holding zero. Record the raw excursion, never widen commands.
            actual = sim.data.qpos
            pair = guard.contact(actual)
            if pair:
                raise RuntimeError(f"Simulated collision: {pair[0]} / {pair[1]}")
            excess = np.maximum(guard.low - actual, actual - guard.high)
            peak_excess = np.maximum(peak_excess, excess)
            boundary_ticks += int(np.any(excess > 0.))
            if np.any(actual < feedback_low) or np.any(actual > feedback_high):
                raise RuntimeError(f"Simulated position outside feedback limits, excess {peak_excess} rad")
            peak_tau = np.maximum(peak_tau, abs(sim.applied))
            peak_v = np.maximum(peak_v, abs(sim.data.qvel))
            peak_error = max(peak_error, float(np.max(abs(sim.reference - sim.data.qpos))))
            saturation += int(sim.clipped)
            if tick < round(.5 * sim.rate) or ctrl.is_moving():
                continue
            measured = pose(sim.data.qpos)
            position = float(1000 * np.linalg.norm(measured.translation - target.translation))
            angle = float(np.rad2deg(np.linalg.norm(pin.log3(measured.rotation.T @ target.rotation))))
            if position <= 2. and angle <= .8 and np.max(abs(sim.data.qvel)) <= .025:
                if not resting:
                    arrived = sim.data.time
                resting += 1
                if resting >= round(sim.rate):
                    break
            else:
                resting = 0
        else:
            raise RuntimeError("Did not remain within tolerances for one second in the 30 s simulation")
        if not ctrl.wait_until_idle(0):
            raise RuntimeError(ctrl.last_error or "Unconfirmed arrival")
        if saturation:
            raise RuntimeError(f"Simulated drives saturated for {saturation} ticks")
        return dict(offline_only=True, arm=arm, mode=mode, tcp=sim.end_effector_frame,
                    plant="nominal + synthetic friction", payload_kg=payload_kg,
                    model_sha256=hashlib.sha256(Path(_resolve_urdf(sim.urdf_path)[0]).read_bytes()).hexdigest(),
                    identified_urdf_sha256=ctrl.dynamics.urdf_sha256, identified_npz_sha256=ctrl.dynamics.npz_sha256,
                    start_deg=list(map(float, start_deg)), start_xyz_m=initial.translation.tolist(),
                    goal_xyz_m=target.translation.tolist(), final_deg=np.rad2deg(sim.data.qpos).tolist(),
                    final_error_mm=position, final_rotation_error_deg=angle, stable_from_s=arrived,
                    total_s=sim.data.time, peak_drive_nm=peak_tau.tolist(), peak_speed_rad_s=peak_v.tolist(),
                    mechanical_limit_ticks=boundary_ticks, peak_mechanical_excess_rad=peak_excess.tolist(),
                    peak_joint_tracking_rad=peak_error, saturation_ticks=saturation)
    finally:
        ctrl.end(home=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("rs", "dm"), required=True)
    parser.add_argument("--mode", choices=("mit", "posvel"))
    parser.add_argument("--start-deg", nargs=6, type=float, required=True)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--delta-mm", type=float, nargs=3, help="Relative base XYZ with fixed orientation")
    target.add_argument("--target-deg", type=float, nargs=6, help="Absolute joint angles")
    parser.add_argument("--payload-kg", type=float, default=0.)
    parser.add_argument("--speed", type=float, default=.25, help="Reference limit in rad/s")
    parser.add_argument("--identified-urdf", type=Path)
    parser.add_argument("--identified-npz", type=Path)
    parser.add_argument("--out", type=Path)
    args = vars(parser.parse_args())
    dest = args.pop("out")
    try:
        result = check_pose(**args)
    except (ValueError, RuntimeError, OSError) as exc:
        result = dict(offline_only=True, rejected=str(exc))
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    print(text)
    if dest:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text + "\n", encoding="utf-8")
    if "rejected" in result:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
