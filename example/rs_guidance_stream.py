"""Single-writer RobStride feedback and MIT scheduling for RS examples 11 and 12."""

from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from queue import SimpleQueue
import signal
from threading import Thread, current_thread, main_thread

import numpy as np

from example import b601_exit
from reBotArm_control_py.calibration.drive import TunedDrive
from reBotArm_control_py.controllers.guided_home import GUIDED_RATE_HZ


FEEDBACK_HZ = 100.
JOINT_DAMPING = .08  # N·m·s/rad, nominal joint spring damping
# One RS position count (2π / 16384), rounded up for float32 status frames.
RS_COUNT_RAD = np.deg2rad(.022)
_SEND_PERIOD = 1. / GUIDED_RATE_HZ
_READ_PERIOD = 1. / FEEDBACK_HZ


class ImpedanceLog:
    """Keep CSV formatting and file writes out of the RS send loop."""

    def __init__(self, writer):
        self._writer = writer
        self._rows = SimpleQueue()
        self._worker = Thread(target=self._drain, name="rs-impedance-csv", daemon=True)
        self._error = None

    def _drain(self):
        try:
            while (row := self._rows.get()) is not None:
                self._writer.writerow(row)
        except Exception as exc:
            self._error = exc

    def _check(self):
        if self._error is not None:
            raise OSError(str(self._error)) from self._error

    def writerow(self, row):
        self._check()
        self._rows.put(row)  # The controller supplies a tuple of immutable scalar values.

    def __enter__(self):
        self._worker.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._rows.put(None)
        self._worker.join()
        if exc_type is None:
            self._check()


@dataclass
class GuideSample:
    q: np.ndarray
    stamp: float
    velocity: np.ndarray
    snapshots: list
    axis_stamps: np.ndarray


@dataclass(frozen=True)
class GuideEstimate:
    """One feedback sample, shared by the impedance and compensation calculations."""
    velocity: np.ndarray
    ripple: np.ndarray
    gain: np.ndarray  # Per-axis ON ramp, zero on axes under boundary protection.


class RSImpedanceReturn:
    """Extra impedance terms for the calibrated RS spring example, before task limiting."""

    # Half-strength speeds, not operating limits. The recorded large returns
    # reached 0.4–0.55 m/s, with little motion left below 0.05 m/s.
    LINEAR_SPEED = .20  # m/s
    JOINT_SPEED = 1.    # rad/s
    CROSSING_S = .10
    # Horizontal error times inward speed. At 100 mm and 0.15 m/s
    # the additional vertical damping has half its horizontal weighting.
    HORIZONTAL_CLOSING = .10 * .15  # m²/s
    NEAR_POSITION = .025  # m
    NEAR_ROTATION = .10   # rad
    SETTLE_SPEED = .08    # rad/s
    # The RS J3 sweep had a low-speed peak. Apply at most 30% of its
    # *scaled* Coulomb term, with the trajectory model's velocity envelope.
    J3_SLOW_BOOST = .30
    STRIBECK_SPEED = .12  # rad/s
    COUNT_SPEED = RS_COUNT_RAD * FEEDBACK_HZ
    CSV_FIELDS = (*(f"return_damping_{axis}" for axis in "xyz"),
                  *(f"return_damping_joint{i}" for i in range(1, 7)),
                  "spring_trim_joint3_nm", "spring_trim_joint4_nm",
                  "diagonal_damping_z", "diagonal_brake_z_n",
                  "trim_relief_joint3_nm", "trim_relief_joint4_nm",
                  "settle_brake_joint3_nm", "settle_brake_joint4_nm",
                  "slow_friction_delta_joint3_nm", "slow_friction_delta_joint4_nm",
                  "xy_lift_m_s2", "coupled_brake_z_n")

    def __init__(self, friction_nm):
        # Use the scaled Coulomb magnitudes to size the two spring curves
        # and the low-speed brake. Sliding friction is calculated separately.
        self.trim_peak = np.asarray(friction_nm[2:4], dtype=float)
        self._width2 = (2. * self.trim_peak)**2
        self.linear_d = np.zeros(3)
        self.joint_d = np.zeros(6)
        self.trim = np.zeros(6)
        self.diagonal_d = 0.
        self.diagonal_force = 0.
        self.trim_relief = np.zeros(2)
        self.settle_brake = np.zeros(2)
        self._slow_fraction = np.zeros(2)
        self.slow_delta = np.zeros(2)
        self.xy_lift = self.coupled_force = 0.

    @classmethod
    def _weight(cls, error, velocity, half_speed):
        # Error points toward the reference. Keep braking through a crossing,
        # then fade it as travel away from the reference grows. Multiplying
        # this nonnegative gain by -velocity always opposes that velocity.
        away = np.minimum(np.sign(velocity) * error, 0.)
        v2 = velocity * velocity
        return v2 / (v2 + half_speed**2 + (away / cls.CROSSING_S)**2)

    def clear(self):
        self.linear_d.fill(0.)
        self.joint_d.fill(0.)
        self.trim.fill(0.)
        self.diagonal_d = 0.
        self.diagonal_force = 0.
        self.trim_relief.fill(0.)
        self.settle_brake.fill(0.)
        self._slow_fraction.fill(0.)
        self.slow_delta.fill(0.)
        self.xy_lift = self.coupled_force = 0.

    def _vertical_brake(self, tuning, damping, error, twist, z_mobility):
        # In an oblique return the arm can still be closing rapidly in XY
        # after passing the reference height. Keep this part independent of
        # the Z error so it brakes the climb on both sides of that crossing.
        closing = max(0., float(error[:2] @ twist[:2]))
        up = max(0., float(twist[2]))
        if not closing or not up or damping[2] <= 0.:
            return
        used = damping[2] + self.linear_d[2]
        lateral = closing**2 / (closing**2 + self.HORIZONTAL_CLOSING**2)
        weight = lateral * up**2 / (up**2 + self.LINEAR_SPEED**2)
        self.diagonal_d = max(0., tuning.gains[2] - used) * weight
        if z_mobility is not None and z_mobility[2] > 0.:
            # Only oppose upward acceleration induced by the current XY
            # wrench. The Z damper stays dissipative even past the crossing.
            xy = tuning.stiffness[:2] * error[:2] - (damping[:2] + self.linear_d[:2]) * twist[:2]
            self.xy_lift = max(0., float(z_mobility[:2] @ xy))
            if self.xy_lift > 0.:
                room = max(0., 2. * tuning.gains[2] - used - self.diagonal_d)
                # Smoothly share the remaining headroom. No division by a
                # small vertical mobility or inversion of a tool-space matrix.
                extra = weight * room * self.xy_lift / (self.xy_lift + z_mobility[2] * room * up)
                self.diagonal_d += extra
                self.coupled_force = -extra * up
        self.diagonal_force = -self.diagonal_d * up  # Diagnostic only, already in linear_d.
        self.linear_d[2] += self.diagonal_d

    def _settle(self, tuning, error, elastic, qd, joint_weight, estimate):
        # Smoothly localize the adjustment around the original tool pose.
        # No dwell timer, latched rest pose or delayed restoring increment.
        distance2 = ((error[:3] @ error[:3]) / self.NEAR_POSITION**2
                     + (error[3:] @ error[3:]) / self.NEAR_ROTATION**2)
        near = 1. / (1. + distance2**2)
        trim = self.trim[2:4]
        # J3 and J4 can be several degrees off in opposite directions at
        # nearly the right tool pose. Compare each unweighted spring torque
        # with that joint's friction scale before winding down its pull.
        a2 = self.trim_peak**2
        gap2 = elastic**2
        travel = np.divide(gap2, gap2 + a2, out=np.zeros(2), where=a2 > 0.)
        arrival = near * (1. - travel)
        # Relieve only the extra spring when the calibrated cogging command
        # already pulls the same way. Keep the full trim if they oppose.
        aligned = np.maximum(0., np.sign(trim) * estimate.ripple[2:4] * estimate.gain[2:4])
        denom = a2 + aligned**2
        np.divide(arrival * trim * aligned**2, denom, out=self.trim_relief, where=denom > 0.)
        trim -= self.trim_relief

        # Hand off from sliding assistance to braking continuously. The
        # correction cannot start motion at rest or persist after a reversal.
        v = estimate.velocity[2:4]
        moving = v*v / (v*v + self.COUNT_SPEED**2)
        inward = np.where(elastic * v > 0., travel * moving, 0.)
        self._slow_fraction[:] = -arrival * (1. - moving)
        self._slow_fraction[0] += self.J3_SLOW_BOOST * inward[0] * np.exp(-(v[0] / self.STRIBECK_SPEED)**2)
        self._slow_fraction *= joint_weight

        # The filtered speed is sign-aligned and bounded by the current
        # encoder derivative. Convert drag to an equivalent gain on that
        # derivative so the logged joint D includes the entire adjustment.
        raw = qd[2:4]
        u = v / self.SETTLE_SPEED
        strength = near * (1. - inward) * joint_weight * min(1., tuning.joint_d / JOINT_DAMPING)
        self.settle_brake[:] = -strength * estimate.gain[2:4] * self.trim_peak * u / (1. + u*u)
        self.joint_d[2:4] += np.divide(-self.settle_brake, raw, out=np.zeros(2), where=raw != 0.)

    def shape_friction(self, friction, restoring):
        """Shape only admitted J3/J4 assistance, within the same restoring effort."""
        axes = friction[2:4]
        delta = self._slow_fraction * np.clip(axes, -self.trim_peak, self.trim_peak)
        room = restoring[2:4]
        self.slow_delta[:] = np.clip(axes + delta, -room, room) - axes
        axes += self.slow_delta

    def update(self, tuning, damping, error, twist, joint_error, qd, joint_weight, *,
               mass, estimate=None, z_mobility=None):
        self.clear()
        if mass:
            # Keep the existing cap on mass-based gains and leave orientation
            # damping unchanged. The fixed mode retains its fixed gains.
            d = damping[:3]
            headroom = np.maximum(0., 2. * tuning.gains[:3] - d)
            self.linear_d[:] = np.minimum(.5 * d, headroom) * self._weight(
                error[:3], twist[:3], self.LINEAR_SPEED)
            self._vertical_brake(tuning, damping, error, twist, z_mobility)
            damping = damping.copy()
            damping[:3] += self.linear_d

        if joint_weight > 0.:
            if mass:
                self.joint_d[:] = joint_weight * tuning.joint_d * self._weight(
                    joint_error, qd, self.JOINT_SPEED)
            # Odd, memoryless spring. For linear spring torque s and peak a,
            # s / (1 + (s / 2a)^2) peaks at |s|=2a and fades on large pulls.
            # No integral buildup while held, no fixed bias at the reference.
            s = tuning.joint_k * joint_error[2:4]
            np.divide(s * self._width2, self._width2 + s*s,
                      out=self.trim[2:4], where=self._width2 > 0.)
            self.trim[2:4] *= joint_weight
            if mass and estimate is not None:
                self._settle(tuning, error, s, qd, joint_weight, estimate)
        return damping

    def csv_values(self):
        return (*self.linear_d, *self.joint_d, *self.trim[2:4],
                self.diagonal_d, self.diagonal_force, *self.trim_relief, *self.settle_brake,
                *self.slow_delta, self.xy_lift, self.coupled_force)


class RSGuideCompensation:
    """Calibrated torque terms for the ON phase only, using the same six status frames."""

    def __init__(self, dynamics, profile, *, tuned_impedance):
        self.drive = TunedDrive(dynamics, profile)
        self.cogging = any(np.any(scale) for scale in profile.ripple_scale)
        self._friction_scale = np.asarray(profile.friction_scale)
        friction_axes = (self._friction_scale > 0.) & ((dynamics.fc > 0.) | (dynamics.fv > 0.))
        self.return_friction = bool(tuned_impedance and np.any(friction_axes))
        self.rebound = RSImpedanceReturn(self._friction_scale * dynamics.fc) if tuned_impedance else None
        self.ripple = np.zeros(6)
        self.friction = np.zeros(6)
        self.peak_ripple = np.zeros(6)
        self.peak_friction = np.zeros(6)
        self.off()

    def off(self):
        self._angle = None
        self._engagement = 0.
        self.ripple.fill(0.)
        self.friction.fill(0.)
        if self.rebound is not None:
            self.rebound.clear()

    def _velocity(self, frame):
        # Differentiate a low-pass position for compensation only. A stationary
        # encoder alternating between adjacent bins must not switch friction sign.
        if self._angle is None:
            self._angle = frame.q.copy()
            self._stamps = frame.axis_stamps
            return np.zeros(6)
        dt = frame.axis_stamps - self._stamps
        self._stamps = frame.axis_stamps
        delta = frame.q - self._angle
        interval = .018 + dt  # Backward Euler, 18 ms filter time constant.
        self._angle += delta * dt / interval
        velocity = (delta - np.clip(delta, -RS_COUNT_RAD, RS_COUNT_RAD)) / interval
        # Don't carry a previous direction into the phase lead or friction
        # when this axis has already stopped or reversed.
        return np.clip(velocity, np.minimum(frame.velocity, 0.), np.maximum(frame.velocity, 0.))

    def estimate(self, frame, now, dt, outside):
        """Advance the velocity filter and phase lead exactly once per ON sample."""
        if self._angle is not None:
            self._engagement = min(1., self._engagement + dt / .10)
        velocity = self._velocity(frame)
        u = self._engagement
        ripple = (self.drive.ripple_torque(frame.q, velocity, now - frame.axis_stamps)
                  if self.cogging else np.zeros(6))
        gain = np.full(6, u*u*(3. - 2.*u))
        gain[outside] = 0.
        return GuideEstimate(velocity, ripple, gain)

    def apply(self, estimate, task, limit, *, spring=None):
        """Add only the share that fits alongside the original bounded task.

        The caller still applies the joint 2 brake and boundary projection.
        """
        self.ripple[:] = estimate.ripple
        self.friction.fill(0.)
        if self.return_friction and spring is not None:
            # No planned velocity, acceleration lead or static kick in guidance.
            # Assist motion toward the spring only while the damped task
            # still requests torque in that direction.
            friction = self._friction_scale * self.drive.dyn.friction(estimate.velocity)
            toward = (spring * friction > 0.) & (task * friction > 0.)
            restoring = np.minimum(np.abs(spring), np.abs(task))
            self.friction[:] = np.where(toward, np.clip(friction, -restoring, restoring), 0.)
            self.rebound.shape_friction(self.friction, restoring)
        # Keep the UI ceiling and give the original task priority. Scale the
        # two contributions together so the log accounts for the actual sum.
        extra = self.ripple + self.friction
        room = np.maximum(0., limit - np.sign(extra) * task)
        scale = np.divide(room, np.abs(extra), out=np.ones(6), where=extra != 0.)
        scale = np.minimum(estimate.gain, scale)
        self.ripple *= scale
        self.friction *= scale
        if self.rebound is not None:
            self.rebound.slow_delta *= scale[2:4]
        task += self.ripple + self.friction
        np.maximum(self.peak_ripple, np.abs(self.ripple), out=self.peak_ripple)
        np.maximum(self.peak_friction, np.abs(self.friction), out=self.peak_friction)

    def report(self):
        report = {"cogging": self.cogging, "return_friction": self.return_friction,
                  "peak_ripple_nm": self.peak_ripple.tolist(), "peak_friction_nm": self.peak_friction.tolist()}
        if self.rebound is not None:
            report["spring_trim_peak_nm_j3_j4"] = self.rebound.trim_peak.tolist()
        return report


class Cadence:
    """Record completed six-axis operations without per-packet disk I/O."""

    def __init__(self):
        self.count = self.intervals = 0
        self.last = None
        self.elapsed = self.max_gap = 0.

    def record(self, now):
        if self.last is not None:
            gap = now - self.last
            self.max_gap = max(self.max_gap, gap)
            self.elapsed += gap
            self.intervals += 1
        self.last = now
        self.count += 1

    def report(self):
        return dict(count=self.count, mean_hz=self.intervals / self.elapsed if self.elapsed > 0. else None,
                    max_gap_ms=self.max_gap * 1000.)


def _next_slot(origin, period, now):
    """Both grids share one origin, so coincident deadlines stay aligned."""
    # Compensate for rounding when two monotonic() readings differ by an
    # exact multiple of the period. Skip missed slots without catch-up bursts.
    return origin + (int((now - origin + 1.e-9) / period) + 1) * period


class RSGuideStream(list):
    """One active-report stream and one motor writer from takeover through HOME.

    The caller computes a command for each new 100 Hz sample. Between updates
    next_feedback() sends the previous command on the independent 250 Hz grid.
    During homing the caller uses poll_tick() to advance position on every send.
    Neither path requests a position register or enables a motor.
    """

    def __init__(self, motors, joints, bus, *, clock, check_status, max_age):
        super().__init__(motors)
        self.joints = joints
        self._poll = bus.poll_feedback_once
        self._clock = clock
        self._status = check_status
        self._max_age = max_age
        self._stats = {}
        self._mode_events = deque(maxlen=128)
        self._pending = {}
        self._last_packet = None
        self._capturing_startup = self.exit_requested = False
        self.rechecks = self.cached = 0
        self.waiting = False
        self.stage("startup")

    @contextmanager
    def startup_interrupts(self):
        """Before takeover, abort. After verified enable, finish the gravity ramp
        and go straight to the normal return without entering hand guiding.
        """
        if current_thread() is not main_thread():
            yield
            return

        def request(*_):
            if not hasattr(self, "sample"):
                raise KeyboardInterrupt
            self.exit_requested = True

        previous = signal.signal(signal.SIGINT, request)
        try:
            self._capturing_startup = True
            yield
        finally:
            self._capturing_startup = False
            signal.signal(signal.SIGINT, previous)

    def stage(self, name):
        if name not in self._stats:
            self._stats[name] = (Cadence(), Cadence(), Cadence())
        else:
            # A retry must not count operator recovery time as a HOME gap.
            for metric in self._stats[name]:
                metric.last = None
        self._sent, self._received, self._gravity = self._stats[name]

    def gravity_updated(self):
        self._gravity.record(self._clock.monotonic())

    def record_mode(self, time_s, source, enabled, boundary_axes, q):
        """Save switches and boundary changes past the four-second startup trace."""
        self._mode_events.append(dict(time_s=float(time_s), source=source, enabled=bool(enabled),
                                      boundary_axes=boundary_axes, q_deg=np.degrees(q).tolist()))

    def report(self):
        return dict(target_send_hz=GUIDED_RATE_HZ, target_feedback_hz=FEEDBACK_HZ,
                    rechecks=self.rechecks, cached_batches=self.cached,
                    mode_events=list(self._mode_events),
                    phases={name: dict(send=sent.report(), feedback=received.report(), gravity=gravity.report())
                            for name, (sent, received, gravity) in self._stats.items()})

    def start(self, check, snapshots):
        """Anchor the first streamed sample after the enabled register handoff."""
        self.check = check
        times = np.full(6, check.previous_stamp)
        self.sample = GuideSample(check.previous_q, check.previous_stamp, np.zeros(6), snapshots, times)
        now = self._clock.monotonic()
        self._after = np.full(6, now)
        self._seen = [(s.feedback_sequence, now) for s in snapshots]
        self._origin = self._send_due = now
        self._read_due = now + _READ_PERIOD

    def _wait_until(self, deadline):
        delay = deadline - self._clock.monotonic()
        if delay > 0.:
            self._clock.sleep(delay)

    def wait_send(self):
        self._wait_until(self._send_due)
        return self._clock.monotonic()

    def _require_fresh(self, stamp):
        if not 0. <= self._clock.monotonic() - stamp <= self._max_age:
            raise RuntimeError("RS 六轴流式位置反馈已过期")

    def _read(self):
        # TemperatureProtection owns active reporting. Drain the receive queue
        # once, then read the same snapshots for control, diagnostics and CSV.
        self._poll()
        snapshots = []
        times = np.empty(6)
        q = np.empty(6)
        for i, (motor, joint) in enumerate(zip(self, self.joints)):
            sampled_at = self._clock.monotonic()
            snap = self._status(motor, joint, True)
            seq = snap.feedback_sequence
            old_seq, old_stamp = self._seen[i]
            if not isinstance(seq, (int, np.integer)) or seq < 0 or seq < old_seq:
                raise RuntimeError(f"{joint.name} RS 反馈序号无效或倒退")
            stamp = sampled_at - snap.feedback_age_s
            # The age exposed by the bridge can jitter. A cached frame never
            # becomes a new sample, including during handoff and rechecks.
            times[i] = old_stamp if seq == old_seq else max(stamp, old_stamp)
            self._seen[i] = seq, times[i]
            q[i] = snap.state.pos
            snapshots.append(snap)
        self._require_fresh(self.sample.stamp)
        if np.any(times <= self._after):
            self.cached += 1
            return None
        self._after = times
        stamp = float(np.min(times))
        self._require_fresh(stamp)
        dt = times - self.sample.axis_stamps
        # Use exactly the original displacement and boundary recheck, but
        # require a distinct status frame instead of requesting mechPos again.
        check = self.check
        suspect = False
        for i, value in enumerate(q):
            jump = check.implausible(i, value, elapsed=dt[i])
            if i in self._pending:
                if jump:
                    raise RuntimeError(f"{self.joints[i].name} 位置反馈复读仍异常"
                                       f"（{self._pending[i]:g} → {value:g} rad）")
            elif jump or check.crossed(i, value):
                self._pending[i] = value
                suspect = True
        if suspect:
            self.rechecks += 1
            return None
        check.rechecked = [self.joints[i].name for i in self._pending]
        self._pending.clear()
        velocity = (q - self.sample.q) / dt
        check.previous_q, check.previous_stamp = q, stamp
        self.sample = GuideSample(q, stamp, velocity, snapshots, times)
        self._received.record(self._clock.monotonic())
        return self.sample

    def poll_tick(self):
        """Service at most one measurement before the next six-axis write."""
        # A 10 ms sample can fall between two 4 ms sends. Do not round the
        # measurement interval to a fixed two or three sends.
        # Like PolicyIK, give a scheduled write priority when both are due
        # together. On an overrun acquire overdue feedback before sending.
        if self._read_due >= self._send_due and self._clock.monotonic() < self._read_due:
            return None
        # Leave time for a different frame on a recheck, even when the
        # previous read and write deadlines fell on the same instant.
        self._wait_until(self._send_due if self.waiting else self._read_due)
        frame = self._read()
        self.waiting = frame is None
        if frame is not None:
            self._read_due = _next_slot(self._origin, _READ_PERIOD, self._clock.monotonic())
        # If one axis is late or suspect, poll again on the next send slot.
        # Keep the last verified command and its original expiry in the meantime.
        return frame

    def next_feedback(self):
        while True:
            frame = self.poll_tick()
            if frame is not None:
                return frame
            self._write(self._last_packet)

    def send(self, positions, kp, kd, torques):
        packet = tuple((float(p), 0., float(k), float(d), float(tau))
                       for p, k, d, tau in zip(positions, kp, kd, torques, strict=True))
        return self._write(packet)

    def _write(self, packet):
        self.wait_send()
        # The command lock in GuidanceMotor still hands control to the SDK
        # immediately on a thermal fault. Ctrl+C waits for a complete batch.
        # The startup handler already defers across the entire batch. Installing
        # a second handler would raise at a packet boundary in the middle of the ramp.
        with nullcontext() if self._capturing_startup else b601_exit._defer_interrupt():
            for motor, command in zip(self, packet, strict=True):
                self._require_fresh(self.sample.stamp)
                motor.send_mit(*command)
            now = self._clock.monotonic()
            self._last_packet = packet
            self._sent.record(now)
            self._send_due = _next_slot(self._origin, _SEND_PERIOD, now)
        return now
