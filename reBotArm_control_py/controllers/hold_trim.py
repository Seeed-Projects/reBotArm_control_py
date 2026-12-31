"""Bounded, leaky position-error integral for the MIT gravity loop."""
from math import exp, expm1, sqrt, tanh

import numpy as np

from ..trajectory.stream import ARRIVAL_SPEED


class RSBaseTrim:
    """J1 only. Keep the reference and the drive's MIT gains unchanged.

    Like PolicyIK's RS tracker, gate travel integration by reference speed
    and unload stored torque on reversal. At rest our position target stays
    fixed, so use signed encoder motion to brake a closing error and retain
    just the bounded correction needed to overcome static friction.
    """
    # Motion uses PolicyIK's J1 integral allowance. The stock 50 Nm/rad
    # drive needs more authority to break stiction at a stop. Keep the
    # static integral within the ~1 Nm seen on the recorded base approach.
    TRAVEL_NM = .6
    HOLD_NM = 1.
    BRAKE_NM = .5

    def __init__(self):
        self._previous = None
        self._slope = self.rate = self.damping = self.gain = 0.

    def set_damping(self, inertia, kp, kd):
        # Single-axis damping estimate with the other joints held. Account
        # for damping already applied by the drive. Never cancel drive Kd.
        self.gain = min(10., max(0., 2. * sqrt(inertia * kp) - kd))

    def observe(self, dt, encoder_error, reference_velocity, active):
        # Filter the derivative of (reference - encoder). Differentiating the
        # same signal on both sides avoids braking a well-tracked moving arm.
        # The drive velocity at rest contains alternating quantization spikes.
        raw = 0. if self._previous is None else (encoder_error - self._previous) / dt
        self._previous = encoder_error
        alpha = -expm1(-dt / .025)
        self._slope += alpha * (raw - self._slope)
        self.rate += alpha * (self._slope - self.rate)
        # Fade in only at low speed. Suppress one encoder count through the
        # cascaded filters and smoothly release the brake on confirmation.
        rate = self.rate - min(.006, max(-.006, self.rate))
        weight = 1. / (1. + (reference_velocity / .05)**2)
        brake = self.BRAKE_NM * tanh(self.gain * rate / self.BRAKE_NM) * weight if active else 0.
        self.damping += -expm1(-dt / .016) * (brake - self.damping)

    def change(self, dt, at_rest, error, reference_velocity, stored, kp, gain):
        if not at_rest:
            speed = min(1., abs(reference_velocity) / .05)
            # Keep the learned holding torque on an axis which stays fixed
            # throughout a vertical edge. Unload it as J1 reverses direction.
            reversing = reference_velocity * stored < 0.
            decay = (8. if reversing else .25) * speed
            residual = error - min(.00175, max(-.00175, error))
            # At the stock RS gains this gives Ki = 7 Nm/(rad s).
            delta = min(7., .14 * kp) * gain * speed * residual * dt
            # Ramp out any extra holding torque instead of clipping it
            # instantaneously on the first moving frame.
            limit = max(self.TRAVEL_NM, abs(stored) * exp(-4. * speed * dt))
        else:
            # The encoder may still be closing a stationary reference. Stop
            # winding up before crossing, then release torque in the old
            # direction without resetting it in a single servo tick.
            closing = error * self.rate < 0.
            coast = min(1., max(0., (abs(self.rate) - .006) / ARRIVAL_SPEED)) if closing else 0.
            residual = error - min(.0004, max(-.0004, error))
            decay = 8. if residual * stored < 0. else 6. * coast
            delta = kp * gain * (1. - coast) * residual * dt
            limit = self.HOLD_NM
        updated = stored * exp(-dt * decay) + delta
        return min(limit, max(-limit, updated)) - stored


class HoldTrim:
    """Correct persistent load errors, then freeze the correction after settling.

    A wider dead band in motion avoids integrating small velocity lag.
    The same state spans motion and hold, so changing modes never steps
    the torque. No adaptation continues once the reference is parked.
    """
    def __init__(self, settings, limits, enabled, variant, *, feedback_hold=False):
        self._travel = settings.tracking_integral_rate if enabled else 0.
        self._hold = settings.hold_integral_rate if enabled else 0.
        self._limits = limits
        self._lead = settings.hold_velocity_lead_s
        if self._lead is None:
            self._lead = .15 if variant == "dm" else 0.
        self._trim = np.zeros(6)
        self._time = self._stable = 0.
        self.feedback_hold = bool(feedback_hold and variant == "rs" and self._hold)
        self.base = RSBaseTrim() if self.feedback_hold else None
        # Only used by the bidirectional cogging measurement. Hold correction
        # is still available for parking and confirming the ends of passes.
        self.measurement_axis = None
        self._quiet_axes = None
        # During takeover there is no requested move to refine.
        self.frozen = self.feedback_hold or not self._hold

    def hold_measured(self):
        """Discard integral and derivative state belonging to a cancelled target."""
        self._trim.fill(0.)
        self._time = self._stable = 0.
        self.frozen = True
        self._quiet_axes = self.measurement_axis = None
        if self.base is not None:
            self.base = RSBaseTrim()

    def observe_arrival(self, dwell, joint_error, threshold):
        """Keep a fixed trim through confirmation. A rejected dwell is reversible."""
        self.frozen = dwell > 0.
        distance = np.abs(joint_error)
        # While a joint is still outside tolerance, do not integrate noise
        # on otherwise aligned axes. If only TCP/rotation is off, allow all
        # axes to close the residual. This never changes the arrival test.
        self._quiet_axes = distance <= .7 * threshold if distance.max() > threshold else None

    def _output(self, torque, kp):
        value = torque + self._trim
        if self.base is not None:
            # Share the existing correction budget with damping.
            limit = min(.12 * self._limits[0], .04 * kp[0])
            value[0] = torque[0] + min(limit, max(-limit, self._trim[0] + self.base.damping))
        return value

    def update(self, dt, at_rest, error, velocity, kp, torque, reference_velocity, peak_speed,
               *, encoder_error=None):
        if not self._hold and not self._travel:
            return torque
        peak = np.max(np.abs(error))
        lead = self._lead if at_rest else 0.
        testing = self.measurement_axis if not at_rest else None
        if self.base is not None:
            self.base.observe(dt, error[0] if encoder_error is None else encoder_error,
                              reference_velocity[0], testing != 0 and (not at_rest or not self.frozen))
        if testing is not None:
            self._trim[testing] *= exp(-dt / .04)
        if not at_rest:
            self._time = self._stable = 0.
            self.frozen = not self._hold
            rate, band = self._travel, .003
            # During a very slow move the static load error persists. Blend
            # towards the hold gains using the entire path's peak speed so a
            # brief reversal on a faster path cannot engage fine correction.
            fine = 0.
            if self._travel and self._hold and peak_speed < ARRIVAL_SPEED:
                u = (peak_speed / ARRIVAL_SPEED) ** 2
                fine = (1. - u) ** 2 * (1. + 2. * u)
                rate += (self._hold - rate) * fine
                band += (.00005 - band) * fine
                lead = self._lead * fine
            first = 1 if self.base is not None else 0
            self._trim[first:] *= np.exp(-.25 * dt * (1. - fine))
        elif not self.frozen:
            self._time += dt
            if not self.feedback_hold:
                if peak < .00022 and np.max(np.abs(velocity)) < .002:
                    self._stable += dt
                else:
                    self._stable = 0.
                self.frozen = self._stable >= .1 or self._time >= 2.2
            rate = self._hold if self._time > .04 else 0.
            band = .0004 if self.feedback_hold else .00005
        else:
            return self._output(torque, kp)
        if rate and peak < .04:
            residual = error - np.clip(error, -band, band)
            if lead:
                # Only the relative velocity closes a moving target's error.
                residual -= lead * np.clip(velocity - reference_velocity, -.008, .008)
            delta = rate * kp * residual * dt
            if self.base is not None:
                delta[0] = self.base.change(dt, at_rest, error[0], reference_velocity[0],
                                            self._trim[0], kp[0], rate)
                if at_rest and self._quiet_axes is not None:
                    delta[self._quiet_axes] = 0.
            if testing is not None:
                delta[testing] = 0.
            # Damping also uses the actuator's torque budget. Allow a
            # correction away from saturation, never wind up into it.
            baseline = self._output(torque, kp)
            saturating = np.abs(baseline + delta) >= self._limits
            delta[saturating & (delta * baseline > 0)] = 0.
            bound = np.minimum(.12 * self._limits, .04 * kp)
            self._trim = np.clip(self._trim + delta, -bound, bound)
        return self._output(torque, kp)
