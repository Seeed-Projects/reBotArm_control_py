"""Packet-by-packet recording and common definitions for all comparison groups."""
import csv
import gzip

import numpy as np
import pinocchio as pin

from ..trajectory.collision import CollisionChecker
from .scenarios import fk


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def _peak(x):
    return float(np.max(np.abs(x)))


def _angle(a, b):
    return float(np.rad2deg(np.linalg.norm(pin.log3(a.rotation.T @ b.rotation))))


def _distance(a, b):
    return float(1000 * np.linalg.norm(a.translation - b.translation))


def _chord(xyz, start, goal):
    displacement = goal.translation - start.translation
    length = np.linalg.norm(displacement)
    if length <= 1.e-10:
        return None, None
    direction = displacement / length
    progress = (xyz - start.translation) @ direction
    projection = start.translation + np.clip(progress, 0., length)[:, None] * direction
    return (float(1000 * np.max(np.linalg.norm(xyz - projection, axis=1))),
            float(1000 * max(0., np.max(progress) - length)))


def _diff(x, dt, initial=None):
    return np.diff(x, axis=0, prepend=(x[:1] if initial is None else initial[None, :])) / dt


class Trace:
    """Record truth after each physical step and the packet that drove it.

    feedback_q/dq are the delayed, noisy measurements available to the
    controller *before* the step. q/dq are undelayed MuJoCo states. The
    reference derivative and transmitted velocity differ in POS_VEL mode.
    """
    def __init__(self, sim, start, goal, case):
        self.sim, self.start, self.goal, self.case = sim, start, goal, case
        self.guard = CollisionChecker(sim.urdf_path)
        self.frame = sim.model.getFrameId(sim.end_effector_frame)
        self.data = sim.model.createData()
        self.samples = []
        self.twist = pin.log6(start.inverse() * goal)

    def append(self, stamp, feedback, v, a, callback_ms):
        sim = self.sim
        q = sim.data.qpos
        actual = fk(sim.model, self.data, self.frame, q)
        reference = fk(sim.model, self.data, self.frame, sim.reference)
        collision = self.guard.contact(q) is not None
        limit = np.any(q < self.guard.low - 1.e-9) or np.any(q > self.guard.high + 1.e-9)
        outside = np.any(sim.reference < self.guard.low - 1.e-9) or np.any(sim.reference > self.guard.high + 1.e-9)
        decoded = sim.decoded_reference
        wire_limit = np.any(decoded < self.guard.low - 1.e-9) or np.any(decoded > self.guard.high + 1.e-9)
        record = {
            "time_s": stamp, "callback_ms": callback_ms, "q": q.copy(), "dq": sim.data.qvel.copy(),
            "feedback_q": feedback[0], "feedback_dq": feedback[1],
            "q_ref": sim.reference.copy(), "q_decoded": decoded.copy(),
            "dq_ref": v, "ddq_ref": a, "packet_v": sim.ref_v.copy(),
            "vlim": sim.vlim.copy() if sim.arm.mode == "posvel" else np.zeros(6),
            "tau": sim.applied.copy(), "ff": sim.ff.copy(),
            "tcp_m": actual.translation.copy(), "rpy": pin.rpy.matrixToRpy(actual.rotation),
            "tcp_ref_m": reference.translation.copy(), "rpy_ref": pin.rpy.matrixToRpy(reference.rotation),
            "tracking_mm": _distance(actual, reference), "tracking_deg": _angle(actual, reference),
            "goal_mm": _distance(actual, self.goal), "goal_deg": _angle(actual, self.goal),
            "limit": int(limit), "command_limit": int(outside), "collision": int(collision),
            "clipped": int(sim.clipped), "wire_limit": int(wire_limit),
        }
        if self.case.kind == "traj":
            u = min(1., stamp / self.case.duration)
            s = u**3 * (10. + u * (-15. + 6. * u))
            ideal = self.start * pin.exp6(self.twist * s)
            record.update(ideal_m=ideal.translation.copy(), ideal_mm=_distance(actual, ideal),
                          ideal_deg=_angle(actual, ideal),
                          quat_xyzw=pin.Quaternion(actual.rotation).coeffs().copy(),
                          ideal_quat_xyzw=pin.Quaternion(ideal.rotation).coeffs().copy())
        self.samples.append(record)

    def finish(self, duration, output):
        """Position jitter is root mean squared displacement about a 1 s window mean.

        Peak-to-peak is the norm of the three axis ranges. Settling is the
        first instant after which *all* remaining samples meet the same
        thresholds, with a minimum observation interval of 160 ms.
        """
        s = {key: np.asarray([row[key] for row in self.samples]) for key in self.samples[0]}
        dt = self.sim.dt
        s["ddq"] = _diff(s["dq"], dt, np.zeros(6))
        s["jerk"] = _diff(s["ddq"], dt)
        s["ref_jerk"] = _diff(s["ddq_ref"], dt)
        t = s["time_s"]
        valid = (s["goal_mm"] <= 2.) & (np.abs(s["dq"]).max(axis=1) <= .025)
        if self.case.kind != "position":
            valid &= s["goal_deg"] <= .8
        invalid_indices = np.where(~valid)[0]
        i = invalid_indices[-1] + 1 if invalid_indices.size else 0
        settle = float(t[i]) if i < len(t) and t[-1] - t[i] >= .16 else None
        window = s["tcp_m"][-round(1. / dt):] * 1000
        jitter = np.linalg.norm(window - window.mean(axis=0), axis=1)
        p2p = float(np.linalg.norm(np.ptp(window, axis=0)))
        distance, overshoot = _chord(s["tcp_m"], self.start, self.goal)
        ref_distance, _ = _chord(s["tcp_ref_m"], self.start, self.goal)
        active = t <= max(duration + 1.e-9, .002)
        if self.case.kind in ("ik", "hold"):
            # A step target has no specified duration. Use a shared interval.
            active = t <= 2.0 + 1.e-9
        v_from_command = _diff(s["q_ref"], dt, self.case.start)
        accel_from_command = _diff(v_from_command, dt, np.zeros(6))
        results = dict(
            reference_s=float(duration), elapsed_s=float(t[-1]),
            final_mm=float(s["goal_mm"][-1]),
            final_deg=None if self.case.kind == "position" else float(s["goal_deg"][-1]),
            tracking_rms_mm=_rms(s["tracking_mm"][active]), tracking_peak_mm=_peak(s["tracking_mm"]),
            tracking_rms_deg=_rms(s["tracking_deg"][active]), tracking_peak_deg=_peak(s["tracking_deg"]),
            peak_speed=_peak(s["dq"]), peak_acceleration=_peak(s["ddq"]), peak_jerk=_peak(s["jerk"]),
            delta_speed=_peak(np.diff(s["dq"], axis=0)),
            delta_acceleration=_peak(np.diff(s["ddq"], axis=0)),
            reference_speed=_peak(s["dq_ref"]), reference_acceleration=_peak(s["ddq_ref"]),
            reference_jerk=_peak(s["ref_jerk"]),
            command_step_rad=_peak(np.diff(s["q_ref"], axis=0, prepend=self.case.start[None, :])),
            command_speed=_peak(v_from_command), command_acceleration=_peak(accel_from_command),
            command_jerk=_peak(_diff(accel_from_command, dt, np.zeros(6))),
            overshoot_mm=overshoot if len(self.case.events) == 1 and self.case.kind != "joints" else None,
            settle_s=settle, jitter_pp_mm=p2p, jitter_rms_mm=_rms(jitter),
            window_settled=bool(settle is not None and t[-1] - settle >= 1.),
            line_max_mm=distance if self.case.kind == "linear" else None,
            reference_line_max_mm=ref_distance if self.case.kind == "linear" else None,
            peak_torque_nm=np.max(np.abs(s["tau"]), axis=0).tolist(),
            peak_feedforward_nm=np.max(np.abs(s["ff"]), axis=0).tolist(),
            torque_delta_nm=_peak(np.diff(s["tau"], axis=0)),
            saturation_ticks=int(s["clipped"].sum()),
            limit_ticks=int(s["limit"].sum()), command_limit_ticks=int(s["command_limit"].sum()),
            decoded_limit_ticks=int(s["wire_limit"].sum()),
            collision_ticks=int(s["collision"].sum()), samples=len(t), period_ms=dt * 1000,
            callback_mean_ms=float(np.mean(s["callback_ms"])),
            callback_p99_ms=float(np.quantile(s["callback_ms"], .99)),
            callback_max_ms=float(np.max(s["callback_ms"])),
            callback_over_period=int(np.sum(s["callback_ms"] > dt * 1000)),
        )
        if self.case.kind == "traj":
            results.update(common_rms_mm=_rms(s["ideal_mm"][active]),
                           common_peak_mm=_peak(s["ideal_mm"][active]),
                           common_rms_deg=_rms(s["ideal_deg"][active]))
        if output is not None:
            columns = {}
            for name, array in s.items():
                if array.ndim == 1:
                    columns[name] = array
                else:
                    for j in range(array.shape[1]):
                        columns[f"{name}_{j + 1}"] = array[:, j]
            with gzip.open(output, "wt", compresslevel=3, newline="") as f:
                csv.writer(f).writerow(columns.keys())
                np.savetxt(f, np.column_stack(list(columns.values())), delimiter=",", fmt="%.12g")
        return results
