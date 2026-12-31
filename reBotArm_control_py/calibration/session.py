"""One servo writer, synchronous telemetry and prevalidated B601 calibration motions."""
from dataclasses import replace
import time

import numpy as np

from ..controllers.measured_motion import MeasuredMotion
from ..trajectory.smooth import MotionLimits, Reference
from .drive import TunedDrive
from .profile import MITProfile
from .metrics import MOTORS, trial_guard
from .sweeps import anchor, preview_home, transfer


COLUMNS = ("t_s", "q_ref_rad", "q_rad", "dq_rad_s", "tau_nm", "gravity_nm",
           "v_ref_rad_s", "a_ref_rad_s2", "age_ms", "mit_tau_nm", "trim_nm",
           "friction_nm", "ripple_nm", "host_kd_nm", "guard", "kp", "kd", "wire_kd",
           "feedback_seq", "feedback_s")


class Trace:
    """One sweep. Reference, torque and gravity are from the same control tick."""
    def __init__(self, rows):
        x = np.asarray(rows, dtype=float)
        if (x.ndim != 2 or x.shape[1] != len(COLUMNS) or len(x) < 40
                or not np.isfinite(x).all() or np.any(np.diff(x[:, [0, -2, -1]], axis=0) <= 0)):
            raise ValueError("扫动时序或反馈数据不完整")
        self.samples = x
        # Commands and feedback don't have identical timestamps. Keep both
        # in the CSV, and compare against the reference at the encoder sample.
        self.t = x[:, -1]
        self.ref = np.interp(self.t, x[:, 0], x[:, 1])
        self.q, self.dq, self.tau, self.g = x[:, 2:6].T
        self.residual = self.tau - self.g
        # Estimate sliding for the friction stage only. Ripple calibration
        # selects samples by the raw motor velocity in each recorded pass.
        lo, hi = np.maximum(self.t[0], self.t-.025), np.minimum(self.t[-1], self.t+.025)
        self.sliding = (np.interp(hi, self.t, self.q) - np.interp(lo, self.t, self.q)) / (hi-lo)
        self.sliding[abs(x[:, 6]) < np.deg2rad(1.5)] = 0.

    @property
    def lockin(self):
        return self.t, self.ref, self.q


class CalibrationController(MeasuredMotion):
    """Live runs use the same takeover, guards, trim, arrival and shutdown as case 15."""

    def __init__(self, robot, identified_urdf, *, calibrating, mit_profile=None):
        super().__init__(robot, arm_control_mode="mit", identified_urdf=identified_urdf,
                         mit_profile=mit_profile, limits=MotionLimits(velocity=np.deg2rad(45.)))
        self.calibrating = calibrating
        self.base = anchor(self.dynamics.variant)
        self.trial = None
        self.rows = []
        self._first_stamp = None
        self._previous_tau = None
        if self._drive is None:
            profile = MITProfile.current(self)
            if calibrating:
                profile = replace(profile, friction_scale=(0.,)*6)
            self._drive = TunedDrive(self.dynamics, self.check(profile))
        elif calibrating:
            raise ValueError("案例 13 使用原始力矩采集，不加载调参文件")

    def check(self, profile):
        return profile.checked(self.dynamics, self._arm_group, self.rebotarm.rate)

    @property
    def profile(self):
        return self._drive.profile

    def preview(self, initial):
        self._prepare_geometry()
        q = self._initial_reference(self._checked_measurement(initial))
        entry = transfer(self._planner, Reference.rest(q), self.base, 30. if self.calibrating else 25.)
        home = preview_home(self._planner, self.base, self.dynamics.variant)
        return entry, home

    def _assert_ok(self):
        if not self._session_ok() or not self._running or self._cancelled:
            raise RuntimeError(self.last_error or self.rebotarm.temperature_stop_reason or "标定控制已停止")
        self.check_phase()

    def check_phase(self):
        if self._drive.guard.muted.any():
            axes = (np.flatnonzero(self._drive.guard.muted) + 1).tolist()
            raise RuntimeError(f"检测到齿槽补偿错相，关节 {axes}，停止试探且不发布参数")

    def prepare_baseline(self, axes):
        """Disable selected cogging terms before takeover and the 2A entry move."""
        if self._running:
            raise RuntimeError("基线须在启动前设置")
        profile = self.profile
        for j in axes:
            profile = profile.edit(j, ripple_scale=0., ripple_lead_s=0.)
        self._drive = TunedDrive(self.dynamics, self.check(profile))

    def switch(self, target, duration=.08):
        # Only the servo interpolates gains. No GUI or file loader mutates
        # joint configuration, gain arrays or a packet already in flight.
        target = self.check(target)
        with self._changed:
            self._assert_ok()
            if self._moving:
                raise RuntimeError("运动期间不允许切换调参候选")
            if self.profile == target:
                return
            self._drive.request(target, duration)
            deadline = time.monotonic() + duration + 1.
            while self._drive.transition is not None:
                self._assert_ok()
                remaining = deadline-time.monotonic()
                if remaining <= 0.:
                    raise RuntimeError("等待控制器应用调参结果超时")
                self._changed.wait(min(.02, remaining))
            self._assert_ok()

    def play(self, path):
        def build(planner, start):
            if (not np.allclose(start.q, path.controls[0, 0], atol=1.e-9, rtol=0)
                    or np.any(start.v) or np.any(start.a)):
                raise ValueError("采集起点与已检查的轨迹不一致")
            return path

        if not self._submit(build, at_rest=True):
            raise RuntimeError(self.last_error or "未能提交标定轨迹")
        if not self.wait_until_idle(path.duration * 1.5 + 15.):
            raise RuntimeError(self.last_error or self.rebotarm.temperature_stop_reason or "标定轨迹未到位")

    def begin(self):
        self._entry_profile = self.profile
        self.start()
        # The actual takeover pose, not the zero-pose preview, determines entry.
        with self._changed:
            initial = self._stream.ref.q.copy()
        path = transfer(self._planner, Reference.rest(initial), self.base, 30. if self.calibrating else 25.)
        self.play(path)

    def _prepare_operator_home(self):
        super()._prepare_operator_home()
        # A Ctrl+C can arrive during a gain ramp or while a single trial is
        # active. Never drive the return under a partially evaluated candidate.
        if self._hold_quiet is not None:
            with self._changed:
                while self._drive.transition is not None:
                    self.check_operator_session()
                    self._changed.wait(.02)
                self._assert_ok()
            self.switch(self._entry_profile)
            super()._prepare_operator_home()

    def park(self, duration):
        self.safe_home(timeout=duration+15.)
        if self.last_error or not self.wait_until_idle(0.):
            raise RuntimeError(self.last_error or self.rebotarm.temperature_stop_reason or "回零未完成")

    def record(self, sweep):
        with self._changed:
            self._assert_ok()
            if self._moving or self.trial is not None:
                raise RuntimeError("前一标定动作尚未结束")
            self.rows = []
            self._first_stamp = self._previous_tau = None
            self.trial = sweep
            self._trim.measurement_axis = sweep.axis if self.calibrating else None
        try:
            self.play(sweep.path)
        finally:
            with self._changed:
                self.trial = self._trim.measurement_axis = None
        return Trace(self.rows)

    def _playback(self, dt):
        q, v = super()._playback(dt)
        trial = self.trial
        # PolicyIK 13 records raw feedback under the SDK's normal motion
        # checks. Only 14 is testing candidate compensation and gains.
        if not self.calibrating and trial is not None and self._moving:
            group, j = self._arm_group, trial.axis
            tau = group.motion_feedback_torque[j]
            effort = min(self.dynamics.limits[j], MOTORS[self.profile.models[j]].effort)
            trial_guard(group.motion_feedback_velocity[j], tau, self._previous_tau,
                        np.deg2rad(trial.speed_deg_s), effort)
            self._previous_tau = tau
        return q, v

    def _after_command(self, dt):
        # Capture the moving portion only. The servo never does CSV, console
        # output, FFT, optimization or a second read from the motor bus.
        self.check_phase()
        trial = self.trial
        if trial is None or not self._moving or self._rest:
            return
        j = trial.axis
        group, drive = self._arm_group, self._drive
        # A fresh servo tick can still hold the preceding CAN frame. The
        # actuator already validated its identity, timestamp and freshness.
        sequence, stamp = group._motion_frames[group._jcfgs[j].name]
        if self.rows and sequence == self.rows[-1][-2]:
            return
        if self._first_stamp is None:
            self._first_stamp = stamp
        feedback_s = stamp - self._first_stamp
        reference_s = feedback_s + group.motion_feedback_age[j]
        g = self.dynamics.gravity(self._last_q)[j]
        self.rows.append((
            reference_s, self._q_target[j], self._last_q[j], group.motion_feedback_velocity[j],
            group.motion_feedback_torque[j], g, self._qd_target[j], self._qdd_target[j],
            group.motion_feedback_age[j]*1.e3, self._mit_command[j], self._trim._trim[j],
            drive.friction[j], drive.ripple[j], drive.damping[j], drive.guard.scale[j],
            drive.params[0, j], drive.params[1, j], min(drive.params[1, j], drive.wire_limit[j]),
            sequence, feedback_s))
