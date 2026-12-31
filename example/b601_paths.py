"""PolicyIK examples 12 and 15, expressed as Cartesian paths for control_py.

The path convention follows LAN-GER/Rebot-PolicyIK at 5d43b15. No PolicyIK
runtime, checkpoints, calibration files or device code are required here.
"""
from dataclasses import dataclass
from math import cos, pi, sin

import numpy as np
import pinocchio as pin


def _progress(u, ramp):
    """Symmetric velocity ramps with zero acceleration at both ends."""
    if u > .5:
        return 1. - _progress(1. - u, ramp)
    if u >= ramp:
        return (u - .5 * ramp) / (1. - ramp)
    x = u / ramp
    return ramp * x**4 * (2.5 - 3. * x + x*x) / (1. - ramp)


@dataclass(frozen=True)
class Orbit:
    kind: str
    loops: int
    samples_per_loop: int
    amplitude: float  # metres for a circle, radians for a pivot
    policyik_grid: bool = False

    @property
    def spiral(self):
        return self.kind in ("CONE", "YZ", "XY")

    @property
    def intervals(self):
        if not self.policyik_grid:
            return (self.loops + int(self.spiral)) * self.samples_per_loop
        return self.loops * self.samples_per_loop + 2 * self.ramp_samples

    @property
    def ramp_samples(self):
        return max(12, self.samples_per_loop // 2) if self.spiral else 0

    def turns(self, u):
        total = self.loops + int(self.spiral)
        return total * _progress(u, .5 / (total + .5))

    def sample_fractions(self):
        """Retain each PolicyIK waypoint under control_py's smooth time law."""
        if not self.policyik_grid:
            return None
        ramp = self.ramp_samples
        middle = np.linspace(0., self.loops, self.loops * self.samples_per_loop + 1)
        if ramp:
            entry = np.arange(ramp) / (2 * ramp)
            angles = np.r_[entry, .5 + middle, self.loops + 1. - entry[::-1]]
        else:
            angles = middle
        # Invert the monotone progress function. Add intermediate samples
        # wherever the slow start or stop would leave a long IK interval.
        times = [0.]
        for angle in angles[1:-1]:
            lo, hi = 0., 1.
            for _ in range(48):
                mid = (lo + hi) / 2
                if self.turns(mid) < angle:
                    lo = mid
                else:
                    hi = mid
            times.append((lo + hi) / 2)
        times.append(1.)
        counts = np.ceil(np.diff(times) * self.intervals).astype(int)
        return np.interp(np.arange(counts.sum() + 1), np.r_[0, counts.cumsum()], times)

    def pose(self, center, rpy, turns):
        """Return to the centre after the full turns, without a stop at each knot."""
        xyz = np.array(center, dtype=float)
        angles = np.array(rpy, dtype=float)
        theta = 2. * pi * turns
        if self.spiral:
            # Half a turn to leave the centre, full turns, half a turn back.
            blend = min(1., 2. * turns, 2. * (self.loops + 1. - turns))
            radius = self.amplitude * .5 * (1. - cos(pi * blend))
            pair = radius * np.array([cos(theta), sin(theta)])
            if self.kind == "CONE":
                angles[1:] += pair
            elif self.kind == "YZ":
                xyz[1:] += pair
            else:
                xyz[:2] += pair
        else:
            axis = {"ROLL": 0, "PITCH": 1, "YAW": 2}[self.kind]
            angles[axis] += self.amplitude * sin(theta)
        return pin.SE3(pin.rpy.rpyToMatrix(angles), xyz)


@dataclass(frozen=True)
class Step:
    name: str
    xyz: tuple
    rpy: tuple
    orbit: Orbit | None = None
    line_from: tuple | None = None

    def submit(self, ctrl):
        if self.orbit is not None:
            return ctrl.follow_orbit(self)
        if self.line_from is not None:
            return ctrl.move_linear_pose(*self.xyz, *self.rpy)
        return ctrl.move_to_pose(*self.xyz, *self.rpy)

    def deviation(self, xyz, phase):
        """Geometric error in metres. Exclude approach moves and spiral ramps."""
        if self.line_from is not None:
            a, b = np.asarray(self.line_from), np.asarray(self.xyz)
            d = b - a
            closest = a + d * np.clip((xyz - a) @ d / (d @ d), 0., 1.)
            return float(np.linalg.norm(xyz - closest))
        if self.orbit is None:
            return None
        delta = xyz - self.xyz
        if self.orbit.kind not in ("XY", "YZ"):
            return float(np.linalg.norm(delta))
        turns = self.orbit.turns(phase)
        if .5 <= turns <= self.orbit.loops + .5:
            x, y, z = delta
            r, off = (np.hypot(y, z), x) if self.orbit.kind == "YZ" else (np.hypot(x, y), z)
            return float(np.hypot(r - self.orbit.amplitude, off))
        return None


def orbit_steps(args, repeat=False):
    point = tuple(args.point)
    rpy = tuple(np.deg2rad(args.center_rpy_deg))
    full = args.policyik_full
    if not repeat:
        yield Step("CENTER", point, rpy)
    if args.mode in ("pivot", "both"):
        for name in ("CONE", "PITCH", "YAW", "ROLL"):
            amp = np.deg2rad(args.roll_deg if name == "ROLL" else args.tilt_deg)
            samples = 36 if full and name != "CONE" else args.samples_per_loop
            yield Step(name, point, rpy, Orbit(name, args.loops, samples, amp, full))
    if args.mode in ("circle", "both"):
        for plane in args.planes:
            name = "YZ" if plane == "front" else "XY"
            yield Step("CIRCLE-" + name, point, rpy, Orbit(name, args.loops, args.samples_per_loop, args.radius, full))


def vertices(plane, center, width, height):
    """Width along Y on both planes. Height along Z (front) or X (base)."""
    w, h = width * .5, height * .5
    result = []
    for horizontal, vertical in ((w, h), (-w, h), (-w, -h), (w, -h), (w, h)):
        offset = (0., horizontal, vertical) if plane == "front" else (vertical, horizontal, 0.)
        result.append(tuple(np.add(center, offset)))
    return result


def rectangle_steps(args, repeat=False):
    for plane in args.planes:
        center = getattr(args, plane + "_center")
        angles = tuple(np.deg2rad(getattr(args, plane + "_rpy_deg")))
        corners = vertices(plane, center, args.width, args.height)
        if not repeat or len(args.planes) > 1:
            yield Step(plane.upper() + "_START", corners[0], angles)
        for i, (a, b) in enumerate(zip(corners, corners[1:]), 1):
            yield Step(f"{plane.upper()}_E{i}", b, angles, line_from=a)
