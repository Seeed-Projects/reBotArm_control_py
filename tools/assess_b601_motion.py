"""Score a recorded TCP trajectory against its time-aligned target. File input only.

External CSV uses seconds, millimetres and unit quaternions in x,y,z,w order.
The measurement and the reference must already share a frame and a clock.
No best-fit shift is applied. The output does not authorize a hardware run.
"""
import argparse
import csv
from dataclasses import dataclass
import gzip
import json
from pathlib import Path

import numpy as np

POSE = ("x_mm", "y_mm", "z_mm", "qx", "qy", "qz", "qw")
EXTERNAL = ("time_s", *POSE, *("ref_" + name for name in POSE))
SIMULATION = ("time_s", *(f"{name}_{i+1}" for name, width in
               (("tcp_m", 3), ("quat_xyzw", 4), ("ideal_m", 3), ("ideal_quat_xyzw", 4)) for i in range(width)))


@dataclass
class Record:
    source: str
    t: np.ndarray
    actual: np.ndarray
    reference: np.ndarray


def _angles(a, b):
    # The absolute dot product treats q and -q as the same orientation.
    return 2. * np.rad2deg(np.arccos(np.clip(abs(np.sum(a * b, axis=1)), 0., 1.)))


def load_record(path, duration):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as file:
        header = next(csv.reader(file), [])
        simulated = set(SIMULATION).issubset(header)
        names = SIMULATION if simulated else EXTERNAL
        if not set(names).issubset(header) or len(set(header)) != len(header):
            raise ValueError("Missing or duplicate columns. Expected " + ",".join(EXTERNAL))
        data = np.loadtxt(file, delimiter=",", usecols=[header.index(k) for k in names], ndmin=2)
    if not np.isfinite(duration) or duration <= 0.:
        raise ValueError("Expected a finite positive duration in seconds")
    if len(data) < 3 or not np.isfinite(data).all():
        raise ValueError("Insufficient or nonfinite measurements")
    t, actual, ref = data[:, 0], data[:, 1:8], data[:, 8:15]
    if (t[0] < 0. or t[0] > .05 or t[-1] < duration + 1.16 - 1.e-9 or np.min(np.diff(t)) <= 0.
            or np.max(np.diff(t)) > .05 + 1.e-9):
        raise ValueError("Need synchronized, increasing time, gaps <= 50 ms and >= 1.16 s after motion")
    for pose in (actual, ref):
        if simulated:
            pose[:, :3] *= 1000.
        q = pose[:, 3:]
        sizes = np.linalg.norm(q, axis=1)
        if np.max(abs(sizes - 1.)) > .001:
            raise ValueError("Expected unit quaternions in xyzw order")
        q /= sizes[:, None]
        signs = np.sum(q[1:] * q[:-1], axis=1) < 0.
        q[1:] *= np.cumprod(np.where(signs, -1., 1.))[:, None]
    hold = ref[t >= duration]
    if (np.max(np.linalg.norm(hold[:, :3] - ref[-1, :3], axis=1)) > 1.e-4
            or np.max(_angles(hold[:, 3:], ref[-1:, 3:])) > 1.e-4):
        raise ValueError("Reference must be stationary after the requested motion duration")
    return Record("MuJoCo" if simulated else "external CSV (source unverified)", t, actual, ref)


def _grid(t, pose, times):
    v = np.column_stack([np.interp(times, t, col) for col in pose.T])
    v[:, 3:] /= np.linalg.norm(v[:, 3:], axis=1, keepdims=True)
    return v


def _same_reference(a, b, duration):
    if a.source != b.source:
        raise ValueError("Cannot mix simulation and external data")
    times = np.linspace(max(a.t[0], b.t[0]), duration, max(2, round(duration*500)))
    p, q = (_grid(r.t, r.reference, times) for r in (a, b))
    if (np.max(np.linalg.norm(p[:, :3] - q[:, :3], axis=1)) > .05
            or np.max(_angles(p[:, 3:], q[:, 3:])) > .05):
        raise ValueError("Different timed target trajectories or coordinate frames")


def score(record, duration):
    t, actual, ref = record.t, record.actual, record.reference
    # Uniform, common evaluation times to avoid overweighting dense capture bursts.
    grid = np.linspace(0., duration, max(1, round(duration*500)) + 1)[1:]
    x, goal = _grid(t, actual, grid), _grid(t, ref, grid)
    err = np.linalg.norm(x[:, :3] - goal[:, :3], axis=1)
    angle = _angles(x[:, 3:], goal[:, 3:])
    window = t > t[-1] - 1. + 1.e-9
    rest = actual[window]
    xyz = rest[:, :3]
    position = np.linalg.norm(xyz - ref[-1, :3], axis=1)
    rotation = _angles(rest[:, 3:], ref[-1:, 3:])
    displacement = xyz - xyz.mean(axis=0)
    jitter = float(np.linalg.norm(np.ptp(xyz, axis=0)))
    return dict(source=record.source, duration_s=duration, samples=len(t), window_samples=len(rest),
                max_gap_ms=1000. * float(np.max(np.diff(t))),
                tracking_rms_mm=float(np.sqrt(np.mean(err**2))),
                tracking_rms_deg=float(np.sqrt(np.mean(angle**2))),
                tracking_max_mm=float(err.max()), tracking_max_deg=float(angle.max()),
                final_mm=float(position[-1]), final_deg=float(rotation[-1]),
                hold_worst_mm=float(position.max()), hold_worst_deg=float(rotation.max()),
                jitter_pp_mm=jitter, jitter_rms_mm=float(np.sqrt(np.mean(np.sum(displacement**2, axis=1)))),
                within_2mm_08deg=bool(position.max() <= 2. and rotation.max() <= .8),
                within_1mm_05deg=bool(position.max() <= 1. and rotation.max() <= .5),
                jitter_within_03mm=jitter <= .3)


def assess(candidate, baseline=None, duration=2.):
    record = load_record(candidate, duration)
    result = {"candidate": score(record, duration)}
    if baseline is not None:
        base = load_record(baseline, duration)
        _same_reference(record, base, duration)
        result["baseline"] = score(base, duration)
        old = result["baseline"]["tracking_rms_mm"]
        gain = 1. - result["candidate"]["tracking_rms_mm"] / old if old > 1.e-9 else None
        result["improvement_percent"] = 100. * gain if gain is not None else None
        result["improved_at_least_30_percent"] = gain >= .30 if gain is not None else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--duration", type=float, default=2., help="Motion duration before stationary reference")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = assess(args.candidate, args.baseline, args.duration)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
