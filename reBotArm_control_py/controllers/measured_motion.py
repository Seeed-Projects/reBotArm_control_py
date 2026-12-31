"""Shared arrival observation for the B601 drawing and calibration examples."""
import time

import numpy as np

from .rebotarm_endpose_controller import RebotArmEndPose
from ..actuator.rebotarm import FEEDBACK_TIMEOUT_S
from ..trajectory.stream import ARRIVAL_SPEED, HOME_DWELL, ReferenceStream


class HomeUnconfirmed(RuntimeError):
    """Only a healthy live session may offer operator recovery."""


class UnsafeHold(RuntimeError):
    """The measured pose cannot safely be converted to a stiff position hold."""


class RSArrivalSpeed:
    """Observe motion for arrival only. Do not feed this into motor commands."""

    def __init__(self):
        self.encoder = np.zeros(6)
        self.motor = np.zeros(6)

    def update(self, delta, velocity, dt):
        # Stationary RS logs contain large, alternating motor velocity
        # samples despite encoders moving by only one count. Check both the
        # short-term encoder slope and motor speed over the dwell timescale.
        self.encoder += -np.expm1(-dt / .025) * (delta / dt - self.encoder)
        self.motor += -np.expm1(-dt / .16) * (velocity - self.motor)
        return np.maximum(np.abs(self.encoder), np.abs(self.motor))


class MeasuredMotion(RebotArmEndPose):
    """Use the same RS feedback criteria for tuning and drawings."""
    _feedback_hold = True

    def _reset(self, q):
        super()._reset(q)
        self._rs_arrival = RSArrivalSpeed() if self.dynamics.variant == "rs" else None
        self._hold_requested = False
        self._hold_quiet = None
        self.home_confirmed = False
        self.home_attempts = 0
        self.home_issue = None

    @property
    def operator_return(self):
        """The local console recovery path is for live RS MIT sessions only."""
        return self._trim.feedback_hold and self._running and self._loop_started

    def check_operator_session(self):
        with self._changed:
            error = self._fault or self.rebotarm.temperature_stop_reason or self.rebotarm.control_loop_error
            if (error or not self.operator_return or not self._allowed(False)
                    or self._draining or self._cancelled or not self.rebotarm._running):
                raise RuntimeError(str(error or "控制循环已停止，未确认回零"))
            if self._tick_stamp and time.perf_counter() - self._tick_stamp > FEEDBACK_TIMEOUT_S:
                raise RuntimeError("控制反馈超时，未确认回零")

    def _advance_reference(self, dt, q, velocity):
        if self._hold_requested:
            # PolicyIK holds the latest encoder posture, not the interrupted
            # waypoint. Check the incoming edge and one tick of momentum too.
            hold = np.clip(q, self._low, self._high)
            coast = np.clip(hold + self._period * velocity, self._low, self._high)
            try:
                self._guard.validate(hold)
            except ValueError as exc:
                raise UnsafeHold(str(exc)) from exc
            for a, b in ((q, hold), (self._stream.ref.q, hold), (q, coast), (coast, hold)):
                if not self._guard.edge_clear(a, b):
                    raise UnsafeHold("中断后的保持路径未通过碰撞检查")
            self._stream = ReferenceStream(hold, self._period, self._limits)
            self._trim.hold_measured()
            self._home_tolerance = self._goal_pose = None
            self._hold_requested = False
            self._hold_quiet = 0.
            # The normal completion notification follows both output writes.
            self._moving = True
        elif self._hold_quiet is not None:
            if self._stream.path is not None:
                self._hold_quiet = None
            elif dt > 2. * self._period or np.max(np.abs(self._arrival_v)) > ARRIVAL_SPEED:
                self._hold_quiet = 0.
            else:
                self._hold_quiet += dt
        return super()._advance_reference(dt, q, velocity)

    def hold_for_operator(self):
        """Cancel active and queued motion on the servo's next verified sample."""
        with self._changed:
            self.check_operator_session()
            self._hold_requested = True
            deadline = time.monotonic() + 2. * FEEDBACK_TIMEOUT_S
            while self._hold_requested or self._moving:
                self.check_operator_session()
                if time.monotonic() >= deadline:
                    raise RuntimeError("未收到保持指令写入确认")
                self._changed.wait(.01)
            self.check_operator_session()

    def _prepare_operator_home(self):
        """Wait for a stationary hold after cancellation, never resume a path."""
        with self._changed:
            deadline = time.monotonic() + 3.
            while self._hold_quiet is not None and self._hold_quiet < HOME_DWELL:
                self.check_operator_session()
                if time.monotonic() >= deadline:
                    raise HomeUnconfirmed("保持时关节速度未稳定")
                self._changed.wait(.02)

    def return_for_operator(self):
        """Use the newly planned duration, including on a mid-edge cancellation."""
        self.check_operator_session()
        self._prepare_operator_home()
        self.check_operator_session()
        self.home_attempts += 1
        failure = self._return_home()
        self.check_operator_session()
        if failure or self.last_error:
            raise HomeUnconfirmed(failure or self.last_error)
        self.home_confirmed = True

    def _arrival_velocity(self, q, velocity, dt):
        if self._rs_arrival is not None:
            return self._rs_arrival.update(q - self._last_q, velocity, dt)
        return super()._arrival_velocity(q, velocity, dt)

    def _arrival_joint_tolerance(self):
        # A measured RS wrist/base residual of 2–3 mrad can persist with a
        # stable sub-mm TCP. Preserve the SDK's TCP, orientation, speed and
        # dwell checks. This example-specific tolerance never changes a packet.
        if self.dynamics.variant == "rs":
            return np.deg2rad(.2)
        return super()._arrival_joint_tolerance()
