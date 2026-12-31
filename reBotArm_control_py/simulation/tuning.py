"""Paired MIT hold-tuning trials with randomized loads, delays and inertias.

The same case, feedback noise and plant are used for each candidate. All
settings go through the public Compensation API. No hardware transport.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

import numpy as np
import pinocchio as pin

from ..dynamics import Compensation
from .benchmark import Fit, plant_parameters, run_motion
from .scenarios import cases


# (integral gain in 1/s, velocity lead in seconds on DM). RS uses no lead.
CANDIDATES = ((2., 0.), (3., .15), (2.7, .125), (2.5, .1))
CASES = ("small", "timed", "line", "fine", "pose_line", "retarget", "delay", "reverse", "large")


def _trials(variant, fit, seed, count):
    base, _ = plant_parameters(variant, fit, nominal=False)
    scenarios = {case.name: case for case in cases(variant)}
    rng = np.random.default_rng(seed)
    for i in range(count):
        case = scenarios[CASES[i % len(CASES)]]
        hz = 500 if i % 3 else 250
        coarse = i % 2 == 0
        scale = rng.uniform(.88, 1.12, 6)
        friction = rng.uniform(.7, 1.3, (2, 6))
        plant = {}
        # Every fifth trial uses independent nominal inertias and synthetic friction.
        if i % 5 != 1:
            model = base["dynamics"].copy()
            for j, factor in enumerate(scale, 1):
                body = model.inertias[j].toDynamicParameters()
                model.inertias[j] = pin.Inertia.FromDynamicParameters(factor * body)
            plant = dict(dynamics=model, friction=tuple(friction * np.asarray(base["friction"])))
        options = replace(case.options, position_step=.0004 * coarse, velocity_step=.02 * coarse,
                          mit_command_step=.0004 * coarse, encoder_std=rng.uniform(.00002, .00018),
                          seed=601 + i, payload_kg=0. if i % 4 == 0 else rng.uniform(0., .16),
                          drive_time_s=rng.uniform(.001, .0025), rate_hz=hz,
                          delay_steps=int(rng.uniform(0., .018) * hz))
        meta = dict(run=i, mass_scale=scale.tolist() if plant else None,
                    friction_scale=friction.tolist() if plant else None)
        yield replace(case, options=options), ("B", "C", "C2", "B")[i % 4], plant, meta


def _evaluate(job):
    variant, index, root, seed, count = job
    fit = Fit.hopcan(root, variant)
    rate, lead = CANDIDATES[index]
    lead = lead if variant == "dm" else 0.
    settings = Compensation(hold_integral_rate=rate, hold_velocity_lead_s=lead)
    trials, valid, invalid = [], [], []
    for case, group, plant, meta in _trials(variant, fit, seed, count):
        row = run_motion(variant, "mit", case, group, plant=plant, fit=fit, compensation=settings)
        trials.append(dict(**meta, rate=rate, damping_s=lead, row=row))
        if (row["fault"] or not row["window_settled"] or row["idle_s"] is None
                or row["limit_ticks"] or row["command_limit_ticks"] or row["decoded_limit_ticks"]
                or row["collision_ticks"]):
            invalid.append(meta["run"])
        else:
            valid.append(row)
    summary = dict(rate=rate, damping_s=lead, samples=count, invalid=invalid, seed=seed)
    if valid:
        summary.update(mean_final_mm=mean(r["final_mm"] for r in valid),
                       maximum_final_mm=max(r["final_mm"] for r in valid),
                       mean_settle_s=mean(r["settle_s"] for r in valid),
                       mean_wait_s=mean(r["idle_s"] - r["reference_s"] for r in valid),
                       max_jitter_pp_mm=max(r["jitter_pp_mm"] for r in valid))
    return f"{variant}-{index}", dict(summary=summary, trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopcan-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("artifacts/b601/tuning.json"))
    parser.add_argument("--seed", type=int, default=7113)
    parser.add_argument("--count", type=int, default=36, help="Samples per candidate and arm")
    parser.add_argument("--jobs", type=int, default=1, help="Independent worker processes")
    args = parser.parse_args()
    if min(args.count, args.jobs) <= 0:
        parser.error("--jobs and --count must be positive")
    jobs = [(v, i, args.hopcan_dir, args.seed, args.count)
            for v in ("rs", "dm") for i in range(len(CANDIDATES))]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    if args.jobs == 1:
        results = dict(map(_evaluate, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(jobs))) as pool:
            results = dict(pool.map(_evaluate, jobs))
    args.out.write_text(json.dumps(results, allow_nan=False) + "\n", encoding="utf-8")
    for name, trial in results.items():
        print(name, trial["summary"])
    if any(r["summary"]["invalid"] for r in results.values()):
        raise SystemExit(f"Some results were invalid. See {args.out}")


if __name__ == "__main__":
    main()
