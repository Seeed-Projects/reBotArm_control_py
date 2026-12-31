"""Synchronized C2 quintics with position, speed, acceleration and jerk bounds."""
from dataclasses import dataclass
from math import comb

import numpy as np

from .collision import RESOLUTION


def _six_positive(value, name):
    a = np.asarray(value, dtype=float)
    if a.shape not in ((), (6,)) or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError(f"{name} requires a positive scalar or six finite positive values")
    return np.broadcast_to(a, (6,)).copy()


@dataclass(frozen=True)
class MotionLimits:
    """Scalar or per-axis peak bounds, in radians and seconds."""
    velocity: float | tuple[float, ...] = 1.
    acceleration: float | tuple[float, ...] = 2.5
    jerk: float | tuple[float, ...] = 20.

    def arrays(self):
        return tuple(_six_positive(getattr(self, name), name) for name in ("velocity", "acceleration", "jerk"))


@dataclass(frozen=True)
class Reference:
    q: np.ndarray
    v: np.ndarray
    a: np.ndarray

    @classmethod
    def rest(cls, q):
        return cls(np.array(q, dtype=float), np.zeros(6), np.zeros(6))


def _subdivision():
    """Map degree-five Bezier controls to eight subcurves by de Casteljau."""
    parts = [np.eye(6)]
    for _ in range(3):
        next_parts = []
        for p in parts:
            left, right = [p[0]], [p[-1]]
            while len(p) > 1:
                p = (p[:-1] + p[1:]) * .5
                left.append(p[0])
                right.append(p[-1])
            next_parts.extend((left, right[::-1]))
        parts = np.array(next_parts)
    return np.array(parts)


_SPLIT = _subdivision()


def _controls(points, widths, velocity, accel):
    h = widths[:, None]
    a, b = points[:-1], points[1:]
    d0 = velocity[:-1] * h / 5.
    d1 = velocity[1:] * h / 5.
    return np.stack((a, a + d0, a + 2 * d0 + accel[:-1] * h**2 / 20.,
                     b - 2 * d1 + accel[1:] * h**2 / 20., b - d1, b), axis=1)


def _bounds(controls, widths):
    """All derivatives stay inside their respective control polygons.

    Subdivision tightens the bound without relying on sampled extrema.
    """
    p = _SPLIT[None, ...] @ controls[:, None, ...]
    low, high = p.min(axis=(0, 1, 2)), p.max(axis=(0, 1, 2))
    peaks = []
    for degree in (5, 4, 3):
        p = np.diff(p, axis=2) * (degree * 8 / widths)[:, None, None, None]
        peaks.append(np.max(np.abs(p), axis=(0, 1, 2)))
    return low, high, peaks


def _derivatives(points, widths, sampled):
    velocity, accel = np.zeros_like(points), np.zeros_like(points)
    if len(points) <= 2:
        return velocity, accel
    if sampled and len(points) >= 5:
        # Samples from continuous IK. Differentiate the local quartic
        # at interior knots, sharing both derivatives across each boundary.
        times = np.r_[0., np.cumsum(widths)]
        indices = np.arange(1, len(points) - 1)
        neighbours = np.clip(indices - 2, 0, len(points) - 5)[:, None] + np.arange(5)
        scale = widths[indices, None]
        offsets = (times[neighbours] - times[indices, None]) / scale
        vandermonde = offsets[..., None] ** np.arange(5)
        coeff = np.linalg.solve(vandermonde, points[neighbours] - points[indices, None])
        velocity[indices] = coeff[:, 1] / scale
        accel[indices] = 2. * coeff[:, 2] / scale**2
    else:
        # Local harmonic slopes avoid extrapolating through a joint reversal.
        slopes = np.diff(points, axis=0) / widths[:, None]
        u, v = slopes[:-1], slopes[1:]
        np.divide(2 * u * v, u + v, where=u * v > 0, out=velocity[1:-1])
        accel[1:-1] = 2 * (v - u) / (widths[:-1] + widths[1:])[:, None]
    return velocity, accel


class JointPath:
    """Precomputed polynomial coefficients. Sampling performs no IK or planning."""
    def __init__(self, controls, widths, peaks, speed):
        self.times = np.r_[0., np.cumsum(widths)]
        self.duration = float(self.times[-1])
        self.widths = widths
        self.peaks = peaks
        self.peak_speed = float(np.max(peaks[0]))
        self.speed_limit = speed.copy()
        self.controls = controls
        self.goal = controls[-1, -1].copy()
        self._coeff = np.stack([comb(5, j) * np.diff(controls, n=j, axis=1)[:, 0]
                                for j in range(6)], axis=1)

    def sample(self, t):
        if t >= self.duration:
            return Reference.rest(self.goal)
        i = max(0, int(np.searchsorted(self.times, t, side="right")) - 1)
        h = self.widths[i]
        u = (max(0., t) - self.times[i]) / h
        c0, c1, c2, c3, c4, c5 = self._coeff[i]
        q = ((((c5 * u + c4) * u + c3) * u + c2) * u + c1) * u + c0
        v = ((((5 * c5 * u + 4 * c4) * u + 3 * c3) * u + 2 * c2) * u + c1) / h
        a = (((20 * c5 * u + 12 * c4) * u + 6 * c3) * u + 2 * c2) / h**2
        return Reference(q, v, a)

    def check(self, checker):
        # Local derivative polygons give a conservative arc-length bound
        # even on a reversal with identical endpoints. Evaluate q in batches
        # here, leaving the more expensive q/v/a evaluation for playback.
        for controls, coeff in zip(self.controls, self._coeff):
            peak = 5 * np.linalg.norm(np.diff(controls, axis=0), axis=1).max()
            if peak <= 8 * RESOLUTION:
                count = max(2, int(np.ceil(peak / RESOLUTION)))
                fractions = np.arange(count) / count
            else:
                cuts = _SPLIT @ controls
                peaks = 5 * np.linalg.norm(np.diff(cuts, axis=1), axis=2).max(axis=1)
                counts = np.maximum(1, np.ceil(peaks / RESOLUTION).astype(int))
                fractions = np.concatenate([(i + np.arange(n) / n) / len(cuts)
                                            for i, n in enumerate(counts)])
            for q in np.vander(fractions, 6, increasing=True) @ coeff:
                checker.validate(q)
        checker.validate(self.goal)


def rest_times(distances, limits):
    """Per-axis time of a rest-to-rest minimum jerk move, before synchronization."""
    speed, accel, jerk = limits
    return np.maximum.reduce([1.875 * distances / speed,
                              np.sqrt(5.774 * distances / accel),
                              np.cbrt(60. * distances / jerk)])


def plan_joints(start, targets, bounds, limits, *, duration=None, sampled=False, stop_at_knots=False,
                sample_widths=None):
    """Build a path through six-axis targets. Duration is a lower bound.

    Every nonzero initial derivative is a physical boundary condition and
    remains unchanged during retiming, including during a reversal.
    """
    targets = np.asarray(targets, dtype=float)
    if (targets.ndim != 2 or targets.shape[1] != 6 or len(targets) == 0
            or not np.isfinite(targets).all()):
        raise ValueError("Expected a nonempty array of finite six-axis waypoints")
    if duration is not None and (not np.isfinite(duration) or duration <= 0.):
        raise ValueError("Duration must be positive and finite")
    points = np.vstack((start.q, targets))
    low, high = bounds
    if (points < low - 1e-12).any() or (points > high + 1e-12).any():
        raise ValueError("Target exceeds joint limits")
    if not np.isfinite([start.q, start.v, start.a]).all():
        raise ValueError("Invalid initial reference")
    speed, accel, jerk = limits
    distances = np.abs(np.diff(points, axis=0))
    if sample_widths is not None:
        weights = np.asarray(sample_widths, dtype=float)
        if (not sampled or weights.shape != (len(targets),) or not np.isfinite(weights).all()
                or (weights <= 0.).any() or not np.isclose(weights.sum(), 1.)):
            raise ValueError("Expected positive sample widths summing to one for a sampled path")
        widths = weights * max(.08, duration or 0.)
    elif sampled:
        widths = np.full(len(targets), max(.08, duration or 0.) / len(targets))
    else:
        widths = np.maximum(.08, rest_times(distances, limits).max(axis=1))
        if duration:
            widths *= max(1., duration / widths.sum())
    v, a = _derivatives(points, widths, sampled) if not stop_at_knots else (
        np.zeros_like(points), np.zeros_like(points))
    for _ in range(16):
        if not np.isfinite(widths.sum()):
            break
        v[0], a[0] = start.v, start.a
        controls = _controls(points, widths, v, a)
        minimum, maximum, peaks = _bounds(controls, widths)
        if (minimum < low - 1e-11).any() or (maximum > high + 1e-11).any():
            raise ValueError("Spline would cross joint limits")
        scale = max(np.max(peaks[0] / speed), np.sqrt(np.max(peaks[1] / accel)),
                    np.cbrt(np.max(peaks[2] / jerk)))
        if scale <= 1. + 1e-8:
            return JointPath(controls, widths, peaks, speed)
        scale = max(scale * 1.001, 1.01)
        widths *= scale
        v /= scale
        a /= scale**2
    raise ValueError("Cannot join the path within the specified motion limits")
