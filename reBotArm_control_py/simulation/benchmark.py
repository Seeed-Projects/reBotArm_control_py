"""Reproducible offline comparisons. Run with python -m reBotArm_control_py.simulation.benchmark."""
import argparse
import csv
import json
import platform
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import mujoco
import numpy as np
import pinocchio as pin

from ..actuator import load_cfg
from ..controllers import RebotArmEndPose
from ..dynamics import Compensation, MotionDynamics
from ..kinematics import load_robot_model
from .legacy import LegacyPlayback
from .metrics import Trace
from .model import compare_engines
from .plant import SimulatedArm
from .scenarios import COLLISIONS, cases, poses, submit


@dataclass(frozen=True)
class Fit:
    urdf: Path | None = None
    npz: Path | None = None

    @classmethod
    def hopcan(cls, root, variant):
        base = Path(root) / "Dynamic-Parameter-Identification"
        name = {"rs": "reBot-B601-RS_fixend/urdf/ReBot_Arm_RS_identified.urdf",
                "dm": "reBot-B601_DM_fixend/urdf/reBot-DevArm_identified.urdf"}[variant]
        return cls(base / name, base / "result" / f"ident_{variant}_real" /
                   f"{variant}_real_identified_params.npz")


def plant_parameters(variant, fit, nominal):
    """Same independent plant for all groups, with a deliberate fit mismatch."""
    cfg = load_cfg(f"rebotarm_{variant}.yaml")
    model = load_robot_model(cfg["urdf_path"])
    info = dict(tcp=cfg["end_effector_frame"], urdf=cfg["urdf_path"],
                engines=compare_engines(cfg["urdf_path"], model, cfg["end_effector_frame"], samples=128))
    if not fit.urdf:
        info.update(plant="nominal")
        return {}, info
    d = MotionDynamics(model, fit.urdf)
    info["identified_urdf_sha256"] = d.urdf_sha256
    if fit.npz:
        info["identified_npz_sha256"] = MotionDynamics(model, fit.urdf, fit.npz).npz_sha256
    if nominal:
        info.update(plant="nominal")
        return {}, info
    scaling = [.99, 1.04, .975, 1.02, .97, 1.015]
    for i, factor in enumerate(scaling, 1):
        params = d.model.inertias[i].toDynamicParameters()
        d.model.inertias[i] = pin.Inertia.FromDynamicParameters(params * factor)
    fv, fc = 1.05 * d.fv + .02, .95 * d.fc
    info.update(plant="perturbed_fit", body_scale=scaling, fv=fv.tolist(), fc=fc.tolist())
    return dict(dynamics=d.model, friction=(fv, fc)), info


def run_motion(variant, mode, case, group, *, plant=None, fit=Fit(), output=None, posvel_lead_s=0.,
               compensation: Compensation | None = None):
    """Use the public SDK motion methods and one registered writer per plant."""
    sim = SimulatedArm(variant, case.start, options=case.options, **(plant or {}))
    start, targets = poses(sim, case)
    goal = targets[-1]
    trace = Trace(sim, start, goal, case)
    result = dict(variant=variant, mode=mode, case=case.name, group=group, options=asdict(case.options),
                  posvel_lead_s=posvel_lead_s,
                  start_rad=case.start.tolist(), goal_m=goal.translation.tolist(),
                  goal_rpy=pin.rpy.matrixToRpy(goal.rotation).tolist() if case.kind != "position" else None,
                  requests=len(case.events), accepted=0, is_ik=case.kind not in ("joints", "hold"),
                  planning_ms=[], idle_s=None, fault=None)
    controller = None
    try:
        duration = case.duration or 0.
        if group == "A":
            t0 = time.perf_counter()
            LegacyPlayback(sim, mode, case, goal)
            result["planning_ms"].append((time.perf_counter() - t0) * 1000)
            result["accepted"] = len(case.events)
        else:
            known = group.endswith("+")
            if known and (mode != "mit" or not case.options.payload_kg):
                raise ValueError("Known payload comparison requires MIT and a load")
            group = group.removesuffix("+")
            if group == "Bv" and (mode != "posvel" or not posvel_lead_s or case.kind not in ("linear", "traj")):
                raise ValueError("Bv requires a POS_VEL Cartesian trajectory and an explicit lag")
            if group not in ("B", "Bv", "C", "C2") or (group.startswith("C") and (mode != "mit" or not fit.urdf)):
                raise ValueError("Select B or supply a fit and use MIT for C")
            if group == "C2" and not fit.npz:
                raise ValueError("C2 also requires an NPZ")
            if known:
                compensation = replace(compensation or Compensation(), payload_kg=case.options.payload_kg)
            controller = RebotArmEndPose(sim, arm_control_mode=mode, compensation=compensation,
                                         posvel_lead_s=posvel_lead_s,
                                         identified_urdf=fit.urdf if group.startswith("C") else None,
                                         identified_npz=fit.npz if group == "C2" else None)
            controller.start()
        events = {round(stamp / sim.dt): i for i, stamp in enumerate(case.events)}
        tick = 0
        # Same observation horizon for the step and timed baselines. For
        # longer waypoint lists leave space for settling and a fixed 1 s hold.
        while tick * sim.dt < max(6.5, duration + 4.30):
            if controller and tick in events:
                index = events[tick]
                t0 = time.perf_counter()
                accepted = submit(controller, case, targets, index)
                result["planning_ms"].append((time.perf_counter() - t0) * 1000)
                if not accepted:
                    raise ValueError(controller.last_error)
                result["accepted"] += 1
                stream = controller._stream
                if stream.pending:
                    phase, next_path = stream.pending
                    duration = tick * sim.dt + phase - stream.phase + next_path.duration
                else:
                    duration = tick * sim.dt + stream.path.duration
            old_writes = sim.writes
            feedback = sim.feedback
            t0 = time.perf_counter()
            sim.callback(sim, sim.dt)
            cost = (time.perf_counter() - t0) * 1000
            if not sim.control_loop_active or sim.writes != old_writes + 1:
                raise RuntimeError((controller and controller.last_error) or "Expected one packet per tick")
            sim.advance()
            tick += 1
            v = controller._qd_target if controller else sim.ref_v
            a = controller._qdd_target if controller else np.zeros(6)
            trace.append(tick * sim.dt, feedback, v, a, cost)
            if (controller and case.events and tick > max(events) and not controller.is_moving()
                    and result["idle_s"] is None):
                result["idle_s"] = tick * sim.dt
        if controller and not controller.wait_until_idle(0):
            result["fault"] = controller.last_error or "No confirmed arrival"
    except (RuntimeError, ValueError) as exc:
        result["fault"] = str(exc)
    finally:
        if controller:
            controller.end(home=False)
        else:
            sim.disconnect()
    if len(trace.samples) >= 2:
        result.update(trace.finish(duration, output))
    return result


def safety_checks(variant, mode, *, rate_hz=None):
    """The remaining three scenarios. Reject bad requests and inject faults."""
    case = cases(variant)[1]
    bad = COLLISIONS[variant]
    checks = {}

    def start():
        delay = case.options.delay_steps if rate_hz is None else round(.004 * rate_hz)
        sim = SimulatedArm(variant, case.start, options=replace(case.options, rate_hz=rate_hz, delay_steps=delay))
        control = RebotArmEndPose(sim, arm_control_mode=mode)
        control.start()
        sim.step()
        return sim, control

    sim, ctrl = start()
    try:
        for name, command in (
            ("unreachable", lambda: ctrl.move_to_ik(9., 0., 0.)),
            ("nonfinite", lambda: ctrl.move_to_pose(np.nan, 0., 0.)),
            ("self", lambda: ctrl.follow_joint_trajectory([bad["self"]])),
            ("ground", lambda: ctrl.follow_joint_trajectory([bad["ground"]])),
            ("limit", lambda: ctrl.follow_joint_trajectory([[0., 9., 0., 0., 0., 0.]])),
        ):
            rejected = not command()
            sim.step()
            ok = rejected and bool(ctrl.last_error) and not ctrl.is_moving() and sim.arm.enabled
            ok = ok and np.array_equal(sim.reference, case.start)
            checks[name] = dict(passed=bool(ok), reason=ctrl.last_error)
            if name in bad:
                pair = ctrl._guard.contact(bad[name])
                checks[name]["pair_at_goal"] = pair
                checks[name]["passed"] &= bool(pair and (("ground" in pair) == (name == "ground")))
    finally:
        ctrl.end(home=False)
    for name in ("stale", "loss", "nan", "jump", "send", "cycle_timeout", "abnormal_exit"):
        sim, ctrl = start()
        try:
            if not submit(ctrl, case, poses(sim, case)[1]):
                raise RuntimeError(ctrl.last_error)
            for _ in range(10):
                sim.step()
            before, count = sim.reference.copy(), sim.writes
            if name == "stale":
                sim.feedback_age = .12
            elif name == "loss":
                sim.lost = True
            elif name == "nan":
                sim.feedback[0][1] = np.nan
            elif name == "jump":
                sim.feedback[0][0] += sim.model.velocityLimit[0] * sim.dt + .1
            elif name == "send":
                sim.fail_write = True
            if name == "abnormal_exit":
                try:
                    with ctrl:
                        raise ArithmeticError("test interruption")
                except ArithmeticError:
                    pass
            else:
                sim.callback(sim, sim.dt + .12 if name == "cycle_timeout" else sim.dt)
            ok = (not sim.control_loop_active and not sim.arm.enabled and not ctrl.is_moving()
                  and count == sim.writes and np.array_equal(before, sim.reference))
            if name != "abnormal_exit":
                ok = ok and bool(ctrl.last_error) and not ctrl.wait_until_idle(0)
            checks[name] = dict(passed=bool(ok), reason=ctrl.last_error)
        finally:
            ctrl.end(home=False)
    return checks


def save(directory, records, metadata):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "results.json").open("w") as f:
        json.dump(dict(metadata=metadata, runs=records), f, indent=2, allow_nan=False)
    with (directory / "metrics.csv").open("w", newline="") as f:
        keys = list(dict.fromkeys(k for row in records for k in row))
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/b601"))
    parser.add_argument("--profiles", nargs="+", choices=("rs-mit", "dm-mit", "dm-posvel"),
                        default=["rs-mit", "dm-mit", "dm-posvel"])
    parser.add_argument("--cases", nargs="+", choices=[c.name for c in cases("rs")])
    parser.add_argument("--groups", nargs="+", choices=("A", "B", "C", "C2", "B+", "C+", "Bv"))
    parser.add_argument("--hopcan-dir", type=Path, help="Explicitly select the example real fits in a PR checkout")
    for variant in ("rs", "dm"):
        parser.add_argument(f"--{variant}-urdf", type=Path)
        parser.add_argument(f"--{variant}-npz", type=Path)
    parser.add_argument("--nominal-plant", action="store_true", help="Stress-test fits against the nominal model")
    parser.add_argument("--rate", type=float, help="Override the simulated servo rate (Hz)")
    parser.add_argument("--posvel-lead-ms", type=float, default=0.,
                        help="Add a POS_VEL trajectory comparison with an explicit lag estimate in ms")
    parser.add_argument("--quantized", action="store_true",
                        help="Synthetic coarse feedback and MIT setpoints. Not a firmware model.")
    parser.add_argument("--no-traces", action="store_true", help="Skip compressed raw CSV output")
    args = parser.parse_args()
    if args.rate is not None and (not np.isfinite(args.rate) or args.rate <= 0.):
        parser.error("--rate must be positive and finite")
    if not np.isfinite(args.posvel_lead_ms) or args.posvel_lead_ms < 0.:
        parser.error("--posvel-lead-ms must be nonnegative and finite")
    args.out.mkdir(exist_ok=True, parents=True)
    metadata = dict(python=platform.python_version(), numpy=np.__version__, pinocchio=pin.__version__,
                    mujoco=mujoco.__version__, profiles={}, safety={})
    records = []
    failures = []
    for profile in args.profiles:
        variant, mode = profile.split("-")
        fit = Fit(getattr(args, f"{variant}_urdf"), getattr(args, f"{variant}_npz"))
        if args.hopcan_dir:
            if fit.urdf or fit.npz:
                parser.error("Choose either explicit calibration files or --hopcan-dir")
            fit = Fit.hopcan(args.hopcan_dir, variant)
        if fit.npz and not fit.urdf:
            parser.error("For this comparison, supply the URDF alongside the NPZ")
        plant, info = plant_parameters(variant, fit, args.nominal_plant)
        metadata["profiles"][profile] = info
        safety = safety_checks(variant, mode, rate_hz=args.rate)
        metadata["safety"][profile] = safety
        failures.extend(f"{profile}_{key}" for key, item in safety.items() if not item["passed"])
        for case in cases(variant):
            if args.cases and case.name not in args.cases:
                continue
            opts = case.options
            if args.rate is not None:
                # Specify delays in time rather than reusing the 500 Hz tick count.
                opts = replace(opts, rate_hz=args.rate, delay_steps=round(opts.delay_steps * args.rate / 500.))
            if args.quantized:
                opts = replace(opts, position_step=.0004, velocity_step=.02, mit_command_step=.0004)
            case = replace(case, options=opts)
            groups = ["A", "B"] if case.legacy else ["B"]
            if args.posvel_lead_ms and mode == "posvel" and case.kind in ("traj", "linear"):
                groups.append("Bv")
            if fit.urdf and mode == "mit":
                groups.append("C")
                if fit.npz and case.name in ("timed", "payload", "delay", "gravity"):
                    groups.append("C2")
            if case.name == "payload" and mode == "mit":
                groups.extend(["B+", "C+"] if fit.urdf else ["B+"])
            for group in groups:
                if args.groups and group not in args.groups:
                    continue
                name = f"{profile}_{case.name}_{group}"
                csv_path = None if args.no_traces else args.out / (name + ".csv.gz")
                row = run_motion(variant, mode, case, group, plant=plant, fit=fit, output=csv_path,
                                 posvel_lead_s=args.posvel_lead_ms / 1000. if group == "Bv" else 0.)
                records.append(row)
                print(name, "final mm", round(row.get("final_mm", -1), 4), "settle", row.get("settle_s"),
                      "fault", row["fault"], flush=True)
                # Preserve all violations in A. A legacy overshoot is itself
                # experimental data, not a failure of the new motion guard.
                if row["fault"] or (group != "A" and (row["collision_ticks"] or row["limit_ticks"]
                        or row["command_limit_ticks"] or row["decoded_limit_ticks"] or not row["window_settled"])):
                    failures.append(name)
                save(args.out, records, metadata)
    if not records:
        parser.error("No applicable comparison groups. Check profiles, cases, and MIT calibration paths.")
    if failures:
        raise SystemExit("Check these runs in results.json: " + ", ".join(failures))


if __name__ == "__main__":
    main()
