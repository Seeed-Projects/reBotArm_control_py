"""Session-wide temperature protection for RobStride and Damiao drives."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import logging
import math
import threading
import time

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TemperatureLimits:
    alarm_c: float = 110.
    return_zero_c: float = 125.
    disconnect_c: float = 140.

    def __post_init__(self):
        values = (self.alarm_c, self.return_zero_c, self.disconnect_c)
        if not all(map(math.isfinite, values)) or not 0 < values[0] < values[1] < values[2]:
            raise ValueError("Expected finite temperatures: 0 < alarm_c < return_zero_c < disconnect_c")


class TemperatureProtection:
    POLL_S = .5
    HOME_PERIOD_S = .02
    HOME_SPEED = math.radians(30)
    HOME_TOLERANCE = math.radians(2)
    HOME_MAX_AGE_S = .15
    HOME_SETTLE_S = .30

    def __init__(self, joints, motors, limits, stop_loop=None):
        self.joints = {j.name: j for j in joints if j.vendor in ("damiao", "robstride")}
        self.motors = motors
        self.limits = limits
        self.stop_loop = stop_loop
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.home_done = threading.Event()
        self.home_done.set()
        self.thread = None
        self.reason = None
        self.armed = set()
        self.warned = set()
        self.returning = {}
        self.disable_pending = set()
        self.reporting = []

    def start(self):
        with self.lock:
            self.stop.clear()
            self.reason = None
            self.armed.clear()
            self.warned.clear()
            self.disable_pending.clear()
            for name, joint in self.joints.items():
                if joint.vendor == "robstride":
                    # RS request_feedback() is a no-op in motorbridge 0.6.1.
                    self.motors[name].robstride_set_active_report(True)
                    self.reporting.append(name)
            self.thread = threading.Thread(target=self._run, name="rebotarm-temperature", daemon=True)
            self.thread.start()

    def close(self, *, disable_armed=False):
        # Let a thermal return finish while feedback and the bus are still live.
        with self.lock:
            if not self.returning:
                self.stop.set()
        try:
            self.home_done.wait()
        except KeyboardInterrupt:
            self.abort_return()
            raise
        finally:
            self.stop.set()
            if self.thread is not None and self.thread.ident is not None:
                self.thread.join()
            self.thread = None
            if disable_armed:
                self.disable_pending.update(self.armed)
            if self.disable_pending:
                self._disable()
            for name in self.reporting:
                try:
                    self.motors[name].robstride_set_active_report(False)
                except Exception:
                    log.exception("Cannot stop RS telemetry on %s", name)
            self.reporting.clear()
            if disable_armed and self.disable_pending:
                raise RuntimeError(f"失能失败: {sorted(self.disable_pending)}")

    @contextmanager
    def command(self):
        with self.lock:
            if self.reason or self.stop.is_set():
                raise RuntimeError(self.reason or "Temperature monitor closed")
            yield

    def _states(self, request_dm):
        states = {}
        max_age = self.HOME_MAX_AGE_S if self.returning else self.POLL_S * 2
        for name, joint in self.joints.items():
            motor = self.motors[name]
            if request_dm and joint.vendor == "damiao":
                motor.request_feedback()
            sample = motor.get_state_snapshot()
            if sample is not None and 0 <= sample.feedback_age_s <= max_age:
                states[name] = sample.state
        return states

    def _temperature(self, name, state):
        values = [state.t_mos]
        if self.joints[name].vendor == "damiao":
            values.append(state.t_rotor)
        if not all(map(math.isfinite, values)):
            raise RuntimeError(f"{name} 温度反馈无效")
        return max(values)

    def before_enable(self, names):
        """Called under command lock, before enabling any affected drives."""
        names = self.joints.keys() & set(names)
        if not names:
            return
        try:
            states = self._states(True)
            deadline = time.monotonic() + .2
            while not names.issubset(states) and time.monotonic() < deadline:
                time.sleep(.005)
                states = self._states(False)
            self._check(states)
        except Exception as error:
            self._trip(f"温度保护失能: {error}")
            self._disable()
            raise
        if self.reason:
            raise RuntimeError(self.reason)
        if not names.issubset(states):
            raise RuntimeError(f"无法使能，缺少温度反馈: {sorted(names - states.keys())}")
        # Bulk enable can fail partway, so include all attempted motors.
        self.armed.update(names)

    def _disable(self):
        self.returning.clear()
        # A failed bulk disable can skip later motors. Try each one and retry
        # outstanding failures on the next poll.
        for name in tuple(self.disable_pending):
            try:
                self.motors[name].disable()
            except Exception:
                log.exception("温度保护未能失能 %s", name)
            else:
                self.disable_pending.remove(name)
        self.armed.clear()
        self.home_done.set()

    def abort_return(self):
        with self.lock:
            if self.returning:
                self._disable()

    def _trip(self, reason):
        self.reason = reason
        log.error("%s", reason)
        if self.stop_loop is not None:
            self.stop_loop()
        self.disable_pending.update(self.motors)

    def _begin_return(self, states):
        # Read the current hardware mode. Switching modes here can disable or
        # re-enable a loaded joint. Only move drives enabled by this session.
        for name in sorted(self.armed):
            state = states[name]
            joint = self.joints[name]
            motor = self.motors[name]
            if state.status_code == 0:
                continue
            if joint.vendor == "robstride":
                if state.status_code != 2 or (state.arbitration_id >> 16) & 0x3f:
                    raise RuntimeError(f"{name} RS 状态异常")
                mode = {0: "mit", 1: "rs_pp", 2: "vel", 5: "rs_csp"}[motor.robstride_get_param_i8(0x7005, 30)]
            else:
                if state.status_code != 1:
                    raise RuntimeError(f"{name} DM 状态异常")
                mode = {1: "mit", 2: "pos_vel", 3: "vel"}[motor.get_register_u32(10, 30)]
            if not math.isfinite(state.pos):
                raise RuntimeError(f"{name} 回零起点无效")
            start = state.pos
            if joint.vendor == "robstride":
                start = motor.robstride_get_param_f32_host_id(0x7019, joint.feedback_id, 30)
                if not math.isfinite(start) or abs(start - state.pos) > math.radians(5):
                    raise RuntimeError(f"{name} 回零起点与位置反馈不一致")
            self.returning[name] = (start, mode)
        if not self.returning:
            self._disable()
            return
        distance = max(abs(pos) for pos, _ in self.returning.values())
        self.duration = max(3., 1.5 * distance / self.HOME_SPEED)
        self.settled_since = None
        self.speed_configured = False
        self.started = time.monotonic()
        self.home_done.clear()

    def _check(self, states):
        for name, state in states.items():
            if self.joints[name].vendor == "robstride":
                overheat = bool(state.arbitration_id & (1 << 18))
            else:
                overheat = state.status_code in (0x0B, 0x0C)
            if overheat:
                self._trip(f"{name} 已报告硬件过温故障，紧急失能")
                self._disable()
                return
        temperatures = {n: self._temperature(n, s) for n, s in states.items()}
        hot = max(temperatures, key=temperatures.get) if temperatures else None
        if hot is not None:
            temp = temperatures[hot]
            reason = f"{hot} {temp:.1f}°C"
            if temp >= self.limits.disconnect_c:
                self._trip(f"{reason}，温度保护紧急失能")
                self._disable()
                return
            if temp >= self.limits.return_zero_c and not self.reason:
                self._trip(f"{reason}，温度保护回零")
                self._begin_return(states)
                return
        for name, temp in temperatures.items():
            if temp >= self.limits.alarm_c and name not in self.warned:
                log.warning("%s %.1f°C，电机温度报警", name, temp)
                self.warned.add(name)
            elif temp < self.limits.alarm_c - 2:
                self.warned.discard(name)
        missing = self.armed - states.keys()
        if missing:
            raise RuntimeError(f"已使能电机缺少新鲜温度反馈: {sorted(missing)}")

    def _home_step(self, states):
        now = time.monotonic()
        elapsed = now - self.started
        u = min(1., elapsed / self.duration)
        remaining = 1 - u * u * (3 - 2 * u)
        settled = True
        for name, (start, mode) in self.returning.items():
            joint, state, motor = self.joints[name], states[name], self.motors[name]
            rs = joint.vendor == "robstride"
            if state.status_code != (2 if rs else 1) or (rs and (state.arbitration_id >> 16) & 0x3f):
                raise RuntimeError(f"{name} 回零时电机退出运行或报告故障")
            if not math.isfinite(state.pos):
                raise RuntimeError(f"{name} 回零位置无效")
            target = start * remaining
            if abs(target - state.pos) > math.radians(10):
                raise RuntimeError(f"{name} 高温回零跟踪误差超过 10°")
            settled &= abs(state.pos) <= self.HOME_TOLERANCE
            if mode == "mit":
                motor.send_mit(target, 0., joint.kp, joint.kd, 0.)
            elif mode == "pos_vel":
                motor.send_pos_vel(target, self.HOME_SPEED)
            elif mode == "vel":
                speed = 3 * (target - state.pos)
                motor.send_vel(max(-self.HOME_SPEED, min(self.HOME_SPEED, speed)))
            else:
                # Native RS position commands, without mode changes or enable.
                speed_param = 0x7024 if mode == "rs_pp" else 0x7017
                if not self.speed_configured:
                    motor.robstride_write_param_f32(speed_param, self.HOME_SPEED)
                motor.robstride_write_param_f32(0x7016, target)
        self.speed_configured = True
        if u == 1 and settled:
            if self.settled_since is None:
                self.settled_since = now
            elif now - self.settled_since >= self.HOME_SETTLE_S:
                self._disable()
                return
        else:
            self.settled_since = None
        if elapsed > self.duration + 2:
            raise RuntimeError("高温回零超时")

    def _run(self):
        while not self.stop.is_set():
            with self.lock:
                if self.stop.is_set():
                    return
                try:
                    if self.reason and not self.returning:
                        self._disable()
                    else:
                        was_returning = bool(self.returning)
                        states = self._states(True)
                        self._check(states)
                        # Mode readbacks at takeover can take time. Recheck all
                        # sensors on the next tick before the first motion frame.
                        if was_returning and self.returning:
                            self._home_step(states)
                except Exception as error:
                    self._trip(f"温度保护失能: {error}")
                    self._disable()
                period = self.HOME_PERIOD_S if self.returning else self.POLL_S
            self.stop.wait(period)
