"""MIT compensation shared by live calibration and playback of a tuned file.

Only the existing servo callback advances parameters or touches motor feedback.
No bus operations, allocation of Pinocchio models or file I/O here.
"""
from math import exp, radians, sqrt

import numpy as np

from .metrics import MOTORS


class PhaseGuard:
    """Fade an anti-correlated cogging model, with PolicyIK's motion and evidence gates."""
    def __init__(self):
        self.scale = np.ones(6)
        self.muted = np.zeros(6, dtype=bool)
        self.sign = np.zeros(6)
        self.mean = np.zeros((6, 2))
        self.sums = np.zeros((6, 4))
        self.travel = np.zeros(6)
        self.bad_s = np.zeros(6)

    def update(self, dt, velocity, acceleration, residual, model, active=None):
        dt = min(.05, dt)
        leak = exp(-dt / 1.5)
        beta = 1. - exp(-dt / .25)
        for j, v in enumerate(velocity):
            if self.muted[j]:
                self.scale[j] = max(0., self.scale[j]-dt/.15)
                continue
            if active is not None and not active[j]:
                continue
            if not radians(4) <= abs(v) <= radians(35) or abs(acceleration[j]) > .35:
                if abs(v) < radians(2) or abs(acceleration[j]) > .35:
                    self.sign[j] = 0.
                continue
            pair = np.array([residual[j], model[j]])
            if self.sign[j] * v <= 0.:
                self.sign[j] = np.sign(v)
                self.mean[j] = pair
                continue
            self.mean[j] += beta * (pair-self.mean[j])
            y, x = pair-self.mean[j]
            self.sums[j] *= leak
            self.sums[j] += dt * np.array([x*x, x*y, y*y, 1.])
            xx, xy, yy, weight = self.sums[j]
            self.travel[j] += abs(v) * dt
            if self.travel[j] < .35 or weight < .3 or xx < weight*.08**2 or yy <= 1.e-12:
                continue
            if xy < -.25*xx and xy < -.45*sqrt(xx*yy):
                self.bad_s[j] += dt
                if self.bad_s[j] >= .40:
                    self.muted[j] = True
                    self.scale[j] = max(0., self.scale[j]-dt/.15)
            else:
                self.bad_s[j] = max(0., self.bad_s[j]-dt)


class TunedDrive:
    """Apply one validated profile, with smooth transitions between trials."""
    def __init__(self, dyn, profile):
        self.dyn = dyn
        self.profile = profile
        self.wire_limit = np.array([MOTORS[m].wire_kd for m in profile.models])
        self.host_limit = 2.5 if profile.arm == "rs" else 4.
        self.boost = np.array([0., 0., .15, .35, 0., 0.] if profile.arm == "rs"
                              else [.25, .20, .28, 0., 0., 0.])
        self.terms = [tuple(t for t in axis if t[0] > 0) for axis in dyn.ripple_terms]
        self.offset = np.array([sum(c for k, c, _ in axis if k == 0) for axis in dyn.ripple_terms])
        self.order = np.zeros((max(map(len, self.terms)), 6))
        self.cos, self.sin = np.zeros_like(self.order), np.zeros_like(self.order)
        for j, axis in enumerate(self.terms):
            for i, (k, c, s) in enumerate(axis):
                self.order[i, j], self.cos[i, j], self.sin[i, j] = k, c, s
        self.reset()

    def _matrix(self, profile):
        scales = np.zeros((1 + len(self.order), 6))
        for j, factor in enumerate(profile.ripple_scale):
            scales[0, j] = factor[0] if isinstance(factor, tuple) else factor
            scales[1:1+len(self.terms[j]), j] = factor
        return np.vstack((profile.kp, profile.kd, profile.friction_scale, profile.ripple_lead_s, scales))

    def reset(self):
        self.params = self._matrix(self.profile)
        self.transition = None
        self.engagement = 0.
        self.guard = PhaseGuard()
        self.filtered = None
        self.ripple = np.zeros(6)
        self.friction = np.zeros(6)
        self.damping = np.zeros(6)

    def request(self, profile, duration=.08):
        """Install an already checked, immutable target at an idle segment boundary."""
        if self.transition is not None:
            raise RuntimeError("前一组 MIT 参数尚未完成切换")
        self.transition = (self.params, self._matrix(profile), profile, duration, 0.)

    def _advance(self, dt):
        if self.transition is None:
            return
        start, target, profile, duration, elapsed = self.transition
        elapsed += dt
        if elapsed >= duration:
            self.params, self.profile = target, profile
            self.transition = None
        else:
            u = elapsed/duration
            self.params = start + (target-start) * u*u*(3.-2.*u)
            self.transition = start, target, profile, duration, elapsed

    def _cogging(self, dt, q, v, a, age, tau):
        active = np.any(self.params[4:], axis=0)
        if not active.any():
            self.ripple.fill(0.)
            return
        # Correlation must use the measured angle without lead. The transmitted
        # field is advanced separately for frame age and the identified delay.
        if tau is not None:
            phase = self.order*q
            model = self.offset + (self.cos*np.cos(phase) + self.sin*np.sin(phase)).sum(axis=0)
            self.guard.update(dt, v, a, tau-self.dyn.gravity(q), model, active)
        # Keep cogging from stepping at takeover. Gravity remains active immediately.
        u = self.engagement
        self.ripple = u*u*(3.-2.*u) * self.guard.scale * self.ripple_torque(q, v, age)

    def ripple_torque(self, q, v, age):
        """Evaluate the calibrated field without advancing a trajectory or commanding gains."""
        rotor = q + v * (np.clip(age, 0., .02) + self.params[3])
        phase = self.order * rotor
        rolloff = 1. + (self.order*v / (2.*np.pi*26.))**4
        terms = (self.cos*np.cos(phase) + self.sin*np.sin(phase)) * self.params[5:] / rolloff
        return self.offset*self.params[4] + terms.sum(axis=0)

    def command(self, dt, group, q, v, a, *, terminal=False):
        self.engagement = min(1., self.engagement + dt/.10)
        self._advance(dt)
        kp, kd, friction_scale = self.params[:3]
        feedback = group.motion_feedback_velocity
        if feedback is None:
            feedback = np.zeros(6)
        if self.filtered is None:
            self.filtered = feedback.copy()
        else:
            self.filtered += (1.-exp(-dt/.018)) * (feedback - self.filtered)
        wire = np.minimum(kd, self.wire_limit)
        self.damping = np.clip((kd-wire)*(v-self.filtered), -self.host_limit, self.host_limit)
        velocity = v if terminal else v + .025*a
        fc = self.dyn.fc * (1.+self.boost*np.exp(-(v/.12)**2))
        self.friction = friction_scale * (fc*np.tanh(velocity/.04) + self.dyn.fv*v)
        self._cogging(dt, q, v, a, group.motion_feedback_age, group.motion_feedback_torque)
        return kp, wire, self.friction + self.ripple + self.damping
