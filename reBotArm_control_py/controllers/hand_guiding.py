"""RS hand guiding and measured return for examples 9 and 10."""

from collections import deque
import time

import numpy as np

from .measured_motion import MeasuredMotion, UnsafeHold
from .guided_home import GuidedHome, HOME_SPEED, HOME_TOLERANCE
from ..actuator.rebotarm import FEEDBACK_TIMEOUT_S
from ..calibration.metrics import MOTORS
from ..trajectory.collision import RESOLUTION
from ..trajectory.smooth import Reference


class GuideSupport(RuntimeError):
    """A requested hold was declined. The guide loop is still supporting the arm."""


class PolicyIKHandGuiding(MeasuredMotion):
    """Guide, hold and park using only measured gravity and MIT position gains.

    Matches Rebot-PolicyIK 6d11414's RS guide profile. Keep the SDK's single
    writer, fresh feedback, collision checks and measured home confirmation.
    """

    GUIDE_KP = 15.
    GUIDE_KD = .1
    TRANSITION_S = .5
    GUIDE_PERIOD = .01

    def __init__(self, robot, *, identified_urdf, mit_profile=None):
        super().__init__(robot, identified_urdf=identified_urdf, mit_profile=mit_profile)
        if self.dynamics.variant != "rs" or self._arm_control_mode != "mit":
            raise ValueError("手动拖动需要 RS MIT 模式")
        if self._drive is None:
            self._hold_kp = np.array(self._arm_group._mit_kp)
            self._hold_kd = np.array(self._arm_group._mit_kd)
            self._wire_kd = np.array([MOTORS[j.model].wire_kd for j in self._arm_group._jcfgs])
        else:
            self._hold_kp = np.asarray(self._drive.profile.kp)
            self._hold_kd = np.asarray(self._drive.profile.kd)
            self._wire_kd = self._drive.wire_limit

    def _reset(self, q):
        super()._reset(q)
        self._guide_origin = None
        self._enter_guide = False
        self._blend = self._elapsed = self._guide_age = 0.
        self._pending_samples = {}
        self._pending_dt = 0.
        self._returning = False
        self._home_run = self._home_packet = self.last_home = None
        self._sample_issue = self._hold_denied = self.support_reason = None
        self.guide_events = deque(maxlen=32)
        self._started_at = time.monotonic()

    def _takeover_measurement(self, q):
        # PolicyIK's hand-guiding takeover accepts the six measured angles
        # without applying the position controller's absolute feedback bounds.
        return self._finite_measurement(q)

    def _reset_for_takeover(self, measured, target):
        super()._reset_for_takeover(measured, target)
        # Enter guiding BEFORE the first servo tick. Never start with a
        # stiff spring pulling an out-of-range encoder toward a clipped target.
        self._begin_guide(measured)
        reason = self._boundary_reason(measured)
        if reason:
            self._support(measured, reason)
        else:
            self._mit_feedforward = self.dynamics.gravity(measured)
        self._moving = True  # The normal writer acknowledgement follows the first packet.

    def _begin_guide(self, q):
        """Start or resume at the current pose, including after a support interval."""
        self._guide_origin = q.copy()

    def _guide_sample(self, q):
        target = (1. - self._blend) * self._guide_origin + self._blend * q
        return target, self.dynamics.gravity(q)

    def _boundary_reason(self, q, *, returning=False):
        invalid = (q < self._feedback_low) | (q > self._feedback_high)
        if returning:
            # A small negative reading at the folded stop can already be home.
            invalid &= np.abs(q) > HOME_TOLERANCE
        outside = np.flatnonzero(invalid)
        if outside.size:
            return "超出模型范围 " + "、".join(f"J{i+1}" for i in outside)

    def set_hand_guiding(self, enabled):
        """Acknowledge initial guiding or switch modes on the next checked sample."""
        with self._changed:
            self.check_operator_session()
            if enabled == (self._guide_origin is not None):
                if enabled and self._moving:
                    self.wait_until_idle()
                    self.check_operator_session()
                return
            self._enter_guide = enabled
            try:
                # Wait for the servo to acknowledge both the arm and gripper writes.
                self.hold_for_operator()
            finally:
                self._enter_guide = False

    def get_gravity_torques(self):
        with self._changed:
            self.check_operator_session()
            if self._mit_command is None:
                raise RuntimeError("尚未发出重力补偿指令")
            return self._mit_command.copy()

    def hold_for_operator(self):
        with self._changed:
            # Also check at the instant the operator asks. Recovery between
            # this call and the next tick must not trigger a queued return.
            at_stop = (self._returning and self.support_reason == self._boundary_reason(self._last_q)
                       and not self._boundary_reason(self._last_q, returning=True))
            if self.support_reason and not at_stop:
                self.check_operator_session()
                raise GuideSupport(self.support_reason)
            self._hold_denied = None
            super().hold_for_operator()
            if self._hold_denied:
                raise GuideSupport(self._hold_denied)

    def hold_for_return(self):
        """Latch the latest posture on the writer thread before installing the direct return."""
        with self._changed:
            self._returning = True
            try:
                self.hold_for_operator()
            except BaseException:
                self._returning = False
                raise

    def _checked_measurement(self, q):
        if self._returning:
            q = self._finite_measurement(q)
            if not self._boundary_reason(q, returning=True):
                return q
        return super()._checked_measurement(q)

    def _check_playback_feedback(self, q, velocity, dt):
        if self._guide_origin is None:
            return super()._check_playback_feedback(q, velocity, dt)
        # The SDK has already checked the drive status, frame age and sequence.
        # Do not substitute a missing encoder sample or query CAN a second time.
        if (np.shape(q) != (6,) or np.shape(velocity) != (6,)
                or not np.isfinite(q).all() or not np.isfinite(velocity).all()):
            raise RuntimeError("拖动反馈无效")
        age = self._arm_group.motion_feedback_age
        elapsed = dt + self._pending_dt
        previous_age = self._previous_age if self._previous_age is not None else np.zeros(6)
        span = np.maximum(elapsed, elapsed + previous_age - age)
        limit = self._model.velocityLimit[:6]
        jump = abs(q - self._last_q) > limit * span + np.deg2rad(.2)
        suspect = np.flatnonzero(jump | (abs(velocity) > limit))
        if self._pending_samples or suspect.size:
            # Recheck on the next distinct status frame, within the original
            # freshness deadline. A cached frame cannot confirm a fault.
            frames = self._arm_group._motion_frames
            names = self._arm_group.joint_names
            for i, seq in list(self._pending_samples.items()):
                if seq is not None and frames[names[i]][0] == seq:
                    continue
                if i in suspect:
                    raise RuntimeError(f"J{i+1} 新帧复核仍异常，位置 {q[i]:+.5f} rad，速度 {velocity[i]:+.3f} rad/s")
                del self._pending_samples[i]
            for i in suspect:
                self._pending_samples[i] = frames.get(names[i], (None,))[0]
            if self._pending_samples:
                if elapsed + max(previous_age) > FEEDBACK_TIMEOUT_S:
                    raise RuntimeError("拖动反馈复核超时")
                self._pending_dt = elapsed
                axes = "、".join(f"J{i+1}" for i in self._pending_samples)
                self._sample_issue = f"{axes} 速度或位置跳变，等待新帧复核"
                # Do not compute gravity, damping or a new target from a spike.
                return self._last_q.copy(), np.zeros(6)
        self._pending_dt = 0.
        self._previous_age = age
        self._sample_issue = self._boundary_reason(q, returning=self._returning)
        if self._sample_issue is None and (pair := self._guard.contact(q)):
            self._sample_issue = f"模型接触 {pair[0]} / {pair[1]}"
        elif (not self._sample_issue and not self.support_reason
              and np.linalg.norm(q - self._last_checked) > RESOLUTION
              and not self._guard.edge_clear(self._last_checked, q)):
            self._sample_issue = "实测路径存在模型接触"
        self._last_checked = q.copy()
        return q, velocity

    def _support(self, q, reason):
        """Zero position stiffness, keep gravity and guide damping, never chase a clipped pose."""
        if reason != self.support_reason:
            self.guide_events.append((time.monotonic() - self._started_at, reason, q.tolist()))
        self.support_reason = reason
        if self._hold_requested:
            self._hold_denied = reason
            self._hold_requested = False
            self._moving = True  # Acknowledge only after both output writes.
        self._stream.ref = Reference.rest(np.clip(q, self._low, self._high))
        self._mit_feedforward = self.dynamics.gravity(q)
        return self._stream.ref

    def _advance_reference(self, dt, q, velocity):
        self._home_packet = None
        if self._home_run is not None and not self._hold_requested:
            plan = self._home_run
            if plan.finished:
                return self._stream.ref
            target = plan.advance(dt, q)
            if plan.issue:
                # Stop tracking the old target in this very packet. Reuse the
                # verified measured hold, including its one-tick coast check.
                self._hold_requested = True
                return super()._advance_reference(dt, q, velocity)
            self._stream.ref = Reference.rest(target)
            # read_motion_feedback retains the original timestamp on a repeated
            # sequence. Time spent checking geometry must not age a pre-zero
            # sample into a new acknowledgement.
            frames = self._arm_group._motion_frames
            stamps = tuple(frames[name][1] for name in self._arm_group.joint_names)
            self._home_packet = plan, q, stamps
            return self._stream.ref
        if self._guide_origin is not None and self._sample_issue:
            return self._support(q, self._sample_issue)
        if self.support_reason:
            target = np.clip(q, self._low, self._high)
            if not self._guard.edge_clear(q, target):
                return self._support(q, "当前姿态仍有模型接触")
            # Resume compliant following from the new pose, never from the
            # original stiff takeover or a previous failed hold request.
            self.guide_events.append((time.monotonic() - self._started_at, "恢复拖动", q.tolist()))
            self.support_reason = None
            self._begin_guide(target)
            self._blend, self._elapsed, self._guide_age = 1., self.TRANSITION_S, 0.
            self._stream.ref = Reference.rest(target)
            self._mit_feedforward = self.dynamics.gravity(q)
            if not self._hold_requested:
                return self._stream.ref
        if self._hold_requested:
            try:
                ref = super()._advance_reference(dt, q, velocity)
            except UnsafeHold as exc:
                if self._guide_origin is None:
                    raise
                return self._support(q, str(exc))
            self._guide_origin = None
            self._blend = self._elapsed = self._guide_age = 0.
            if self._enter_guide:
                self._begin_guide(ref.q)
                self._hold_quiet = None
                self._mit_feedforward = self.dynamics.gravity(q)
            return ref
        if self._guide_origin is None:
            return super()._advance_reference(dt, q, velocity)

        # Motor status and geometry are checked on every tick. Update the
        # measured guide reference and g(q) together at 100 Hz, even at 250 Hz MIT.
        self._elapsed += dt
        self._guide_age += dt
        if self._guide_age >= self.GUIDE_PERIOD:
            self._guide_age %= self.GUIDE_PERIOD
            t = min(1., self._elapsed / max(self.TRANSITION_S, 1e-6))
            self._blend = t * t * (3. - 2. * t)
            target, feedforward = self._guide_sample(q)
            target = np.clip(target, self._low, self._high)
            if not self._guard.edge_clear(self._stream.ref.q, target):
                return self._support(q, "拖动参考路径存在模型接触")
            self._stream.ref = Reference.rest(target)
            self._mit_feedforward = feedforward
        return self._stream.ref

    def _send_arm_mit(self, dt, q, velocity):
        # Hold and home always use pure measured gravity. No guide correction
        # (including example 10's locked-position integral) can leak into them.
        if self._guide_origin is None:
            self._mit_feedforward = self.dynamics.gravity(q)
        if self.support_reason:
            kp, kd = np.zeros(6), np.full(6, self.GUIDE_KD)
        else:
            kp = self._hold_kp + self._blend * (self.GUIDE_KP - self._hold_kp)
            kd = self._hold_kd + self._blend * (self.GUIDE_KD - self._hold_kd)
        tau = np.clip(self._mit_feedforward, -self.dynamics.limits, self.dynamics.limits)
        self._arm_group.send_mit(self._q_target, vel=np.zeros(6),
                                 kp=self._start_blend.apply(kp, dt),
                                 kd=np.minimum(kd, self._wire_kd),
                                 tau=tau, strict=True)
        self._mit_command = tau

    def _after_command(self, dt):
        # Both the arm and gripper must have been sent. An unrelated in-flight
        # hold packet cannot acknowledge a newly installed plan.
        if self._home_packet is not None:
            with self._changed:
                plan, q, stamps = self._home_packet
                self._home_packet = None
                if plan is self._home_run:
                    plan.written(time.monotonic(), q, stamps)
                    if plan.finished:
                        self._changed.notify_all()

    def _prepare_operator_home(self):
        # hold_for_return already acknowledged the measured hold. The generic
        # motion controller's extra speed/dwell condition is not used here.
        self.check_operator_session()

    def _return_home(self, max_vel=HOME_SPEED, settle_thresh=HOME_TOLERANCE, timeout=None):
        with self._changed:
            if self._guide_origin is not None or self._hold_requested or self._stream.path is not None:
                return "尚未按实测姿态保持"
            start = self._stream.ref.q.copy()
        # The servo owns this checker and validates each outgoing step.
        plan = GuidedHome(start, self.rebotarm.rate, speed=max_vel, guard=self._guard)
        with self._changed:
            self.check_operator_session()
            self._home_run = self.last_home = plan
            try:
                while not plan.finished:
                    self.check_operator_session()
                    self._changed.wait(.01)
                self.check_operator_session()
                return plan.issue
            finally:
                self._home_run = None
