"""RS return shared by examples 3, 4 and 9–12. No bus ownership."""

import math

import numpy as np


GUIDED_RATE_HZ = 250.
HOME_SPEED = math.radians(45.)
HOME_TOLERANCE = math.radians(1.)
ZERO_WAIT_S = .5
_MAX_ACCEL = 1.4
_REFERENCE_LEAD = .04
_CONTROL_DT = 1. / 30.


class GuidedHome:
    """PolicyIK RS direct parking, with a measured ±1° check for this arm.

    Advance once per outgoing MIT packet. Only acknowledge after all writes
    succeeded. A sample captured before the first zero packet cannot confirm it.
    """

    def __init__(self, start, rate_hz=GUIDED_RATE_HZ, *, speed=HOME_SPEED, guard=None):
        self.start = np.array(start, dtype=float)
        if self.start.shape != (6,) or not np.isfinite(self.start).all():
            raise ValueError("回零需要六轴有效角度")
        if not (0. < rate_hz < math.inf and 0. < speed < math.inf):
            raise ValueError("无效的回零发送频率或速度")
        self.period = 1. / rate_hz
        self.guard = guard
        travel = float(np.max(np.abs(self.start)))
        # Rebot-PolicyIK 6d11414, homing branch of _segment_profile.
        self.duration = max(_CONTROL_DT, 2. * travel / min(HOME_SPEED, speed),
                            math.sqrt(5.773502691896258 * travel / _MAX_ACCEL))
        self.timeout = 1.5 * self.duration + 3.
        self.reference = self.start.copy()
        self._peak = -1.875 * self.start / self.duration
        self.phase = self._debt = 0.
        self.first_sent = self.zero_sent = self.last_sent = None
        self.feedback_window = None
        self.writes = 0
        self.measured = None
        self.confirmed = False
        self.issue = None

    @property
    def finished(self):
        return self.confirmed or self.issue is not None

    def advance(self, dt, measured):
        """Limit the reference lead along the six-axis line, without clipping individual joints."""
        if self.finished:
            return self.reference
        if not np.isfinite(dt) or dt < 0.:
            raise RuntimeError("回零发送间隔异常")
        total = dt + self._debt
        step = min(self.period, total)
        self._debt = min(total - step, 2. * self.period)
        step = min(step, _CONTROL_DT, self.duration - self.phase)
        distance = np.abs(self._peak) * step
        room = np.maximum(0., _REFERENCE_LEAD - np.sign(self._peak) * (self.reference - measured))
        fraction = np.divide(room, distance, out=np.ones(6), where=distance > room)
        phase = min(self.duration, self.phase + step * float(np.min(fraction)))
        remaining = 1. - phase / self.duration
        blend = remaining**3 * (10. - 15. * remaining + 6. * remaining**2)
        candidate = self.start * min(1., max(0., blend))
        # In hand guiding, validate each segment before the writer can see it.
        # Keep the last accepted command on rejection, including at the final step.
        if self.guard is not None:
            pair = self.guard.step_contact(measured, self.reference, candidate)
            if pair is not None:
                self.measured = np.array(measured, dtype=float)
                self.issue = f"回零下一步检测到模型碰撞（{pair[0]} / {pair[1]}）"
                return self.reference
        self.phase, self.reference = phase, candidate
        return self.reference

    def written(self, now, measured, sample_stamps):
        """Use acquisition times for all six axes, independent of the next write time."""
        if self.finished:
            return
        q = np.asarray(measured, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise RuntimeError("回零反馈无效")
        self.measured = q.copy()
        self.writes += 1
        self.last_sent = now
        if self.first_sent is None:
            self.first_sent = now
        if self.phase < self.duration:
            if now - self.first_sent >= self.timeout:
                self.issue = "回零轨迹未走完"
        elif self.zero_sent is None:
            self.zero_sent = now
        else:
            stamps = np.asarray(sample_stamps, dtype=float)
            if stamps.shape != (6,) or not np.isfinite(stamps).all():
                self.issue = "回零六轴反馈时间无效"
            else:
                first, last = float(stamps.min()), float(stamps.max())
                self.feedback_window = (first - self.zero_sent, last - self.zero_sent)
                deadline = self.zero_sent + ZERO_WAIT_S
                if last > now:
                    self.issue = "回零反馈时间晚于当前时刻"
                elif last > deadline:
                    self.issue = f"零位反馈超出 {ZERO_WAIT_S:g} 秒窗口"
                elif first > self.zero_sent and np.all(np.abs(q) <= HOME_TOLERANCE):
                    self.confirmed = True
                elif now >= deadline:
                    self.issue = "零位指令后没有六轴新反馈" if first <= self.zero_sent else "回零未到 ±1°"
        if self.issue:
            i = int(np.argmax(np.abs(q)))
            self.issue += f"，最大零位误差 J{i+1}={math.degrees(q[i]):+.3f}°"

    def report(self):
        # Count completed groups of motor writes, independent of feedback polling.
        elapsed = self.last_sent - self.first_sent if self.writes > 1 else 0.
        return dict(start_rad=self.start.tolist(), reference_rad=self.reference.tolist(),
                    measured_rad=None if self.measured is None else self.measured.tolist(),
                    rate_hz=1. / self.period, planned_s=self.duration,
                    writes=self.writes, mean_send_hz=(self.writes - 1) / elapsed if elapsed > 0. else None,
                    zero_sent=self.zero_sent is not None, confirmed=self.confirmed,
                    feedback_window_s=self.feedback_window,
                    tolerance_deg=math.degrees(HOME_TOLERANCE), issue=self.issue,
                    zero_wait_s=None if self.zero_sent is None else self.last_sent - self.zero_sent)
