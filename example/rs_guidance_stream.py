"""Single-writer RobStride feedback and MIT scheduling for RS examples 11 and 12."""

from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from queue import SimpleQueue
import signal
from threading import Thread, current_thread, main_thread

import numpy as np

from example import b601_exit
from reBotArm_control_py.controllers.guided_home import GUIDED_RATE_HZ


FEEDBACK_HZ = 100.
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
