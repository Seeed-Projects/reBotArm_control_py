"""Optional, isolated PolicyIK pose proposal comparison. Run in the PolicyIK environment.

This does not import the motor controller. It uses the original policy's
metadata checks, geometry, motion guards and interpolation for both arms.
Only the six-dimensional proposal (PPO vs damped least squares) changes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


def numerical(jac, residual, _velocity):
    return jac.T @ np.linalg.solve(jac @ jac.T + 1.e-7 * np.eye(6), residual)


def run(variant, count):
    from rebot_policyik_sdk.hardware_config import load_config
    from rebot_policyik_sdk.motion import FINE_REGION, HardwareGeometry, MotionRejected, PlannedMotion
    from rebot_policyik_sdk.motion_planner import ROTATION_WEIGHT, rotation_error
    from rebot_policyik_sdk.policy import JointPolicy
    from rebot_policyik_sdk.pose_io import POSE_INPUTS, POSE_STEP

    cfg = load_config(f"rebotarm_{variant}.yaml")
    policy = JointPolicy(cfg.actor, config=cfg)
    geometry = HardwareGeometry(policy)
    rng = np.random.default_rng(601)
    anchors = np.array([
        [.15, .77, 1.24, -.25, .25, -.22],
        [-.35, 1.18, 1.72, .45, -.44, .32],
        [.75, 1.07, .89, .15, .57, -.50],
        [-1.20, 1.56, .92, .64, -1.20, .003],
    ]) * (1 if variant == "rs" else -1)
    results = []
    rejected_targets = 0
    for index in range(count):
        start = anchors[index % len(anchors)].copy()
        geometry.check_hold(start, start)
        xyz, rotation, _ = policy.fk(start)
        for _ in range(1000):
            target = start + rng.normal(0., .006, 6)
            goal, rot, _ = policy.fk(target)
            miss = np.linalg.norm(xyz - goal)
            angle = np.linalg.norm(rotation_error(rot, rotation))
            if .0015 <= miss <= .0055 and ROTATION_WEIGHT * angle <= FINE_REGION:
                if not geometry.guard.measured_edge_valid(start, target):
                    rejected_targets += 1
                    continue
                geometry.check_hold(target, target)
                break
        else:
            raise RuntimeError("Could not generate a compatible near-pose target")
        for method in ("PPO", "DLS"):
            q, v = start.copy(), np.zeros(6)
            policy.reset(q)
            motion = PlannedMotion(geometry, policy, [q, q], .2, goal, rot, fine_speed=np.deg2rad(5.))
            motion.segment.elapsed = motion.segment.duration
            fault = None
            peak = 0.
            actor = policy.pose_step if method == "PPO" else numerical
            with patch.object(policy, "pose_step", new=actor):
                try:
                    # 100 Hz decision clock, 200 Hz interpolation, the original
                    # 30 Hz pose gate and the same 22/s first-order response.
                    for tick in range(601):
                        pos, actual, _ = policy.fk(q)
                        motion.advance(.01, tick * .01, q, v, pos, actual, .001, interpolate_fine=True)
                        if motion.done:
                            break
                        for _ in range(2):
                            motion.stream_fine(.005, q, v)
                            v = 22. * (policy.reference - q)
                            peak = max(peak, np.max(np.abs(v)))
                            q += .005 * v
                except (MotionRejected, RuntimeError) as exc:
                    fault = str(exc)
            pos, actual, _ = policy.fk(q)
            results.append(dict(arm=variant, method=method, index=index, start=start.tolist(),
                                target=target.tolist(), initial_mm=miss * 1000,
                                initial_deg=np.rad2deg(angle), done=bool(motion.done),
                                calls=motion.policy_evaluations, fault=fault, peak_rad_s=peak,
                                seconds=tick * .01, final_mm=1000 * np.linalg.norm(pos - goal),
                                final_deg=np.rad2deg(np.linalg.norm(rotation_error(rot, actual)))))
    summary = dict(pose_sha256=hashlib.sha256(Path(cfg.pose_actor).read_bytes()).hexdigest(),
                   frame=policy.frame, inputs=POSE_INPUTS, step=POSE_STEP, fine_region=FINE_REGION,
                   rejected_targets=rejected_targets)
    for method in ("PPO", "DLS"):
        rows = [row for row in results if row["method"] == method]
        summary[method] = dict(trials=len(rows), successes=sum(row["done"] for row in rows),
                               **{k: float(np.median([row[k] for row in rows]))
                                  for k in ("final_mm", "final_deg", "peak_rad_s", "seconds", "calls")})
    return dict(summary=summary, trials=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-dir", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("artifacts/b601/policy.json"))
    parser.add_argument("--count", type=int, default=48)
    args = parser.parse_args()
    sys.path.insert(0, str(args.policy_dir.resolve(strict=True)))
    report = {}
    for variant in ("rs", "dm"):
        report[variant] = run(variant, args.count)
        print(variant, report[variant]["summary"], flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
