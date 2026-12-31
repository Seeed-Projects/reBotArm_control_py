"""Paired offline IK trials, independent of the fixed MuJoCo scenarios."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pinocchio as pin

from ..actuator import load_cfg
from ..kinematics import load_robot_model, pad_q_for_model, solve_ik
from ..kinematics.inverse_kinematics import IKParams
from ..trajectory import MotionLimits, TrajPlanParams
from ..trajectory.collision import CollisionChecker
from ..trajectory.planning import MotionPlanner
from ..trajectory.smooth import Reference


def evaluate(variant, count=96, seed=601):
    """Choose reachable, collision-free endpoints without testing the intervening path."""
    if count < 1:
        raise ValueError("Expected a positive trial count")
    cfg = load_cfg(f"rebotarm_{variant}.yaml")
    model = load_robot_model(cfg["urdf_path"])
    data = model.createData()
    frame = model.getFrameId(cfg["end_effector_frame"])
    checker = CollisionChecker(cfg["urdf_path"])
    limits = MotionLimits().arrays()
    planner = MotionPlanner(model, frame, checker, limits, TrajPlanParams())
    rng = np.random.default_rng(seed)
    rows = []
    discarded = 0
    for _ in range(100 * count):
        if len(rows) == count:
            break
        # Uniform initial posture with small, medium and large joint changes.
        spread = (.04, .25, .75)[len(rows) % 3]
        q = rng.uniform(checker.low, checker.high)
        known = q + rng.uniform(-spread, spread, 6)
        if (np.any(known < checker.low) or np.any(known > checker.high)
                or checker.contact(q) or checker.contact(known)):
            discarded += 1
            continue
        target = planner.pose(known)
        old = solve_ik(model, data, frame, target, pad_q_for_model(model, q, 6),
                       IKParams(max_iter=200), controlled_joints=6, max_step=None)
        row = dict(index=len(rows), spread_rad=spread, start_rad=q.tolist(), witness_rad=known.tolist(),
                   old_ik=bool(old.success), old_goal_collision=bool(old.success and checker.contact(old.q)),
                   new_ik=False, planned=False)
        start = time.perf_counter()
        try:
            solution = planner._posture(q, target, False)
            err = pin.log6(planner.pose(solution).inverse() * target).vector
            if not np.isfinite(err).all() or np.linalg.norm(err) > 1.e-6:
                raise RuntimeError("IK reported an inaccurate solution")
            row.update(new_ik=True, q_rad=solution.tolist(),
                       position_error_mm=float(1000 * np.linalg.norm(err[:3])),
                       rotation_error_deg=float(np.rad2deg(np.linalg.norm(err[3:]))),
                       step_rad=float(np.linalg.norm(solution - q)),
                       witness_step_rad=float(np.linalg.norm(known - q)))
            path = planner.joints(Reference.rest(q), [solution], detour=True)
            if any(np.any(peak > maximum + 1.e-6) for peak, maximum in zip(path.peaks, limits)):
                raise RuntimeError("Planner accepted an out-of-bounds reference")
            # Check again on a different grid, with a smaller step than the planner.
            n = max(2, int(np.ceil(path.duration * np.linalg.norm(path.peaks[0]) / np.deg2rad(.25))))
            for t in np.linspace(0., path.duration, n + 1):
                try:
                    checker.validate(path.sample(t).q)
                except ValueError as exc:
                    raise RuntimeError(f"Independent path check failed in trial {len(rows)}") from exc
            row.update(planned=True, segments=len(path.widths), duration_s=path.duration)
        except ValueError as exc:
            row["rejection"] = str(exc)
        row["elapsed_including_recheck_ms"] = 1000 * (time.perf_counter() - start)
        rows.append(row)
    if len(rows) != count:
        raise RuntimeError("Could not find enough pairs of valid endpoints")
    stats = {k: sum(int(r[k]) for r in rows) for k in ("old_ik", "old_goal_collision", "new_ik", "planned")}
    stats.update(trials=count, seed=seed, discarded_endpoint_pairs=discarded,
                 detours=sum(r.get("segments", 0) > 1 for r in rows))
    return dict(summary=stats, trials=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/b601/stress.json"))
    parser.add_argument("--count", default=96, type=int, help="Paired requests per model")
    parser.add_argument("--seed", default=601, type=int)
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    results = {}
    for variant in ("rs", "dm"):
        results[variant] = evaluate(variant, args.count, args.seed)
        print(variant, results[variant]["summary"], flush=True)
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
