"""Servo-side playback. All mutations are under the end-pose controller's condition."""
from dataclasses import dataclass

import numpy as np

from .smooth import JointPath, Reference

ARRIVAL_SPEED = .025  # rad/s, per joint
HOME_DWELL = .20  # seconds between the first and last qualifying encoder samples


def in_home_window(q, velocity, tolerance):
    """Check all six axes against physical zero, not the inset command."""
    return np.max(np.abs(q)) <= tolerance and np.max(np.abs(velocity)) <= ARRIVAL_SPEED


@dataclass(frozen=True)
class Join:
    previous: JointPath | None
    phase: float
    start: Reference


class ReferenceStream:
    """One active polynomial and one replaceable, phase-locked handoff."""
    def __init__(self, q, period, limits):
        self.period = period
        self.limits = limits
        self.ref = Reference.rest(q)
        self.path = None
        self.pending = None
        self.phase = self.elapsed = self.dwell = 0.
        self._home_since = None
        self.pace = 1.
        self.slope = 0.

    def join(self, *, at_rest, lookahead):
        if self.path is None:
            return Join(None, 0., self.ref)
        phase = self.path.duration if at_rest else min(self.phase + lookahead, self.path.duration)
        if self.pending is not None and not at_rest:
            # A stream of new targets must not postpone the handoff forever.
            phase = min(phase, self.pending[0])
        return Join(self.path, phase, self.path.sample(phase))

    def install(self, join, path):
        """Return False if planning missed its handoff. Never play stale samples."""
        if self.path is not join.previous:
            if self.path is not None or not np.array_equal(self.ref.q, join.start.q):
                return False
        if self.path is None or self.phase >= self.path.duration:
            if (not np.allclose(self.ref.q, join.start.q, atol=1e-11, rtol=0)
                    or np.any(join.start.v) or np.any(join.start.a)):
                return False
            self.path, self.pending = path, None
            self.phase = self.elapsed = self.dwell = 0.
            self._home_since = None
            self.pace, self.slope = 1., 0.
        elif self.phase <= join.phase:
            self.pending = join.phase, path
        else:
            return False
        return True

    def advance(self, dt, measured):
        if self.path is None:
            return self.ref
        self.elapsed += dt
        # Stretch a delayed packet rather than jumping across missed samples.
        step = min(dt, 1.2 * self.period)
        lead = np.max(np.abs(measured - self.ref.q))
        wanted = np.clip((.065 - lead) / .035, 0., 1.)
        # Rate and its first derivative change gradually. Apply the chain
        # rule to keep the speed and inverse-dynamics references consistent.
        curvature = 100. * (wanted - self.pace) - 20. * self.slope
        self.slope = np.clip(self.slope + np.clip(curvature, -8., 8.) * step, -1.5, 1.5)
        pace = np.clip(self.pace + self.slope * step, 0., 1.)
        if pace in (0., 1.):
            self.slope = 0.
        self.phase += step * .5 * (pace + self.pace)
        self.pace = pace
        if self.pending is not None and self.phase >= self.pending[0]:
            self.phase -= self.pending[0]
            self.path = self.pending[1]
            self.pending = None
            self.elapsed = self.dwell = 0.
            self._home_since = None
        self.phase = min(self.phase, self.path.duration)
        state = self.path.sample(self.phase)
        v, a = state.v * pace, state.a * pace**2 + state.v * self.slope
        speed, accel, jerk = self.limits
        if (np.any(np.abs(v) > speed + 1e-7) or np.any(np.abs(a) > accel + 1e-7)
                or np.any(np.abs(a - self.ref.a) > jerk * step + 1e-7)):
            raise RuntimeError("Retiming would violate reference limits")
        self.ref = Reference(state.q, v, a)
        return self.ref

    @property
    def at_endpoint(self):
        return self.path is not None and self.phase >= self.path.duration and self.pending is None

    def settled_home(self, dt, q, velocity, tolerance):
        """Parking has a joint-space goal. Never apply TCP hysteresis to zero."""
        if not self.at_endpoint:
            return False
        if dt > 2. * self.period:
            self._home_since = None
        if not in_home_window(q, velocity, tolerance):
            self._home_since = None
        elif self._home_since is None:
            self._home_since = self.elapsed
        self.dwell = 0. if self._home_since is None else self.elapsed - self._home_since
        return self._finish_after(HOME_DWELL)

    def settled(self, dt, position_error, velocity, tcp_mm, rotation, joint_threshold):
        if not self.at_endpoint:
            return False
        # Hysteresis is for measured arrival only. The final set point is
        # already fixed. Once idle, encoder noise cannot restart a correction.
        scale = 1.2 if self.dwell > 0. else 1.
        if (position_error <= joint_threshold * scale and velocity <= ARRIVAL_SPEED * scale
                and tcp_mm <= 2. * scale and rotation <= np.deg2rad(.8) * scale):
            self.dwell += dt
        else:
            self.dwell = 0.
        return self._finish_after(.16)

    def _finish_after(self, duration):
        if self.dwell < duration:
            return False
        self.path = None
        self.ref = Reference.rest(self.ref.q)
        return True
