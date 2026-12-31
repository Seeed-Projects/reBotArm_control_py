"""Shared RS and DM hand guidance and impedance controls for examples 11 and 12."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from copy import copy
import csv
import json
import select
from datetime import datetime
from pathlib import Path
import sys
import time

import numpy as np
import pinocchio as pin
from motorbridge import CallError, Controller, Mode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from example import b601_exit, b601_interactive
from example.rs_guidance_stream import (
    FEEDBACK_HZ, JOINT_DAMPING, RS_COUNT_RAD, ImpedanceLog, RSGuideCompensation, RSGuideStream,
)
from reBotArm_control_py.impedance_panel import PanelText, Tuning, TuningError, open_panel
from reBotArm_control_py.actuator import load_cfg
from reBotArm_control_py.actuator.temperature import TemperatureProtection
from reBotArm_control_py.calibration.metrics import MOTORS
from reBotArm_control_py.calibration.profile import MITProfile
from reBotArm_control_py.controllers.guided_home import GUIDED_RATE_HZ, GuidedHome
from reBotArm_control_py.controllers.cartesian_damping import (
    cartesian_pose_error, damping_torque_from_twist,
    effective_mass_damping, impedance_torque_from_error,
)
from reBotArm_control_py.dynamics import compute_generalized_gravity
from reBotArm_control_py.dynamics.motion import MotionDynamics
from reBotArm_control_py.dynamics.identified_dm import BUNDLED_DM_PARAMS, load_dm_guidance_model, resolve_dm_params
from reBotArm_control_py.dynamics.rs_urdf import LOCAL_RS_URDF, load_rs_urdf
from reBotArm_control_py.dynamics.hopcan_rs import load_fused_rs_model
from reBotArm_control_py.dynamics.identified_rs import DEFAULT_RS_IDENTIFICATION, load_identified_rs_model
from reBotArm_control_py.dynamics.static_rs import STATIC_RS_FITS, load_custom_rs_gravity, load_rs_static_gravity
from reBotArm_control_py.kinematics import get_arm_joint_count, load_robot_model, pad_q_for_model
from reBotArm_control_py.trajectory.collision import CollisionChecker
from reBotArm_control_py.trajectory.sampler import TrajProfile, _apply_profile


DEFAULT_RS_URDF = DEFAULT_RS_IDENTIFICATION.with_name("ReBot_Arm_RS_121.urdf")
HOLD_SECONDS = 1.0
IMPEDANCE_RELEASE_SECONDS = 0.5
# Keep the two pitch joints damped even when the Cartesian controller is OFF.
# Kd only, from the RS gravity configuration. No position spring in guidance.
BASE_KD = (0., 0., 1., 1.5, 0., 0.)
STARTUP_TRACE_AFTER_S = 4.
HANDOVER_WINDOW_S = .25
HANDOVER_OBSERVE_S = .75
HANDOVER_TIMEOUT_S = 2.
HANDOVER_SPAN_RAD = np.deg2rad(.2)
STARTUP_J3_TRAVEL_RAD = np.deg2rad(3.)
STARTUP_J3_WINDOW_RAD = np.deg2rad(1.25)
SAMPLE_PERIOD = 0.02  # DM loops and read-only preflight. RS uses the stream clock once enabled.
MAX_SAMPLE_SECONDS = 0.10
DM_POLL_INTERVAL = .003
DM_RETRY_INTERVAL = .008
ZERO_FEEDBACK_TOLERANCE = np.deg2rad(0.2)
RECOVERY_SETTLE_SECONDS = .2
# Only the DM return uses the settle, hold and unload stages below.
DM_HOME_ENTRY_MARGIN = np.deg2rad(0.5)
DM_HOME_TOLERANCE = np.deg2rad(0.5)
HOME_SUPPORT_SECONDS = 3.
UNLOAD_SECONDS = 2.
TRACKING_TOLERANCE = np.deg2rad(3.0)
DEFAULT_GAINS = (8., 8., 8., .5, .5, .5)
DEFAULT_DAMPING_RATIO = .7
DEFAULT_IMPEDANCE_TORQUE_LIMIT = .80  # N·m per arm joint
MAX_UI_TORQUE_LIMIT = 1.50
DM12_BENCH_TORQUE_LIMIT = 5.0  # Only for active impedance on an isolated fixture.
DEFAULT_STIFFNESS = (45., 45., 45., 2., 2., 2.)
JOINT_STIFFNESS = 2.0  # N·m/rad, per arm joint
JOINT2_BRAKE_RANGE = np.deg2rad(12.)
BOUNDARY_DAMPING = .4  # N·m·s/rad


class GuidanceMotor:
    """Serialize example commands and mechPos reads with the SDK thermal return."""

    def __init__(self, joint, motor, protection):
        self.name = joint.name
        self.motor = motor
        self.protection = protection
        self.get_state_snapshot = motor.get_state_snapshot
        if joint.vendor == "robstride":
            self.robstride_get_fault_report = motor.robstride_get_fault_report

    def request_feedback(self):
        with self.protection.command():
            self.motor.request_feedback()

    def robstride_get_param_f32_host_id(self, *args):
        with self.protection.command():
            return self.motor.robstride_get_param_f32_host_id(*args)

    def enable(self):
        with self.protection.command():
            self.protection.before_enable([self.name])
            self.motor.enable()

    def send_mit(self, *args):
        with self.protection.command():
            self.motor.send_mit(*args)


def check_motor_status(motor, joint, enabled):
    fault, warning = motor.robstride_get_fault_report()
    read_snapshot = getattr(motor, "get_state_snapshot", None)
    if read_snapshot is None:
        if enabled:
            raise RuntimeError("运动模式需要带时间戳的状态反馈，请使用 motorbridge 0.6.1")
        snapshot = None
        state = motor.get_state()
    else:
        snapshot = read_snapshot()
        state = snapshot.state if snapshot is not None else None
    if state is not None:
        # motorbridge 0.6.1 omits fault_code in its Python snapshot. RS
        # supplies the same six flags in bits 16..21 of the CAN identifier.
        fault |= (state.arbitration_id >> 16) & 0x3F
    if fault:
        raise RuntimeError(f"{joint.name} RS 故障 0x{fault:X}，警告 0x{warning:X}")
    if enabled:
        if snapshot is None or state is None or not 0 <= snapshot.feedback_age_s <= MAX_SAMPLE_SECONDS:
            raise RuntimeError(f"{joint.name} 缺少新鲜的 RS 状态反馈")
        if snapshot.state.status_code != 2:
            raise RuntimeError(f"{joint.name} 已退出 RS 运行状态（{snapshot.state.status_code}）")
    return snapshot


def check_dm_status(joint, state, enabled, confirming_enable):
    if (state.can_id, state.arbitration_id) != (joint.motor_id, joint.feedback_id):
        raise RuntimeError(f"{joint.name} DM 反馈 ID 与配置不符")
    fault = getattr(state, "fault_code", 0)
    if fault or state.status_code not in (0, 1):
        raise RuntimeError(f"{joint.name} DM 故障 0x{fault or state.status_code:X}")
    if not np.all(np.isfinite([state.pos, state.vel, state.torq, state.t_mos, state.t_rotor])):
        raise RuntimeError(f"{joint.name} DM 反馈无效")
    if state.status_code == int(enabled):
        return True
    if not enabled:
        raise RuntimeError(f"{joint.name} DM 已使能，停止接管")
    if not confirming_enable:
        raise RuntimeError(f"{joint.name} 已退出 DM 使能状态")
    # A disabled reply may still be in flight immediately after enable().
    return False


def terminal_notice(*args, **kwargs):
    """A closed terminal or log pipe must not interrupt return or cleanup."""
    try:
        print(*args, **kwargs)
    except OSError:
        return False
    return True


class DMFeedbackGroup(list):
    """Motor handles sharing one bus and one receive queue."""

    def __init__(self, motors, bus):
        super().__init__(motors)
        self.poll_feedback_once = bus.poll_feedback_once
        self.recoveries = 0
        self.max_wait = 0.
        self.last_wait = 0.
        self.tail = deque(maxlen=250)
        self.postcheck = ""

    def record_drag(self, elapsed, phase, qd, twist, tau, snapshots):
        # Keep disk I/O outside the control loop, including for --no-ui.
        self.tail.append((elapsed, phase, self.last_wait, *twist, *qd, *tau,
                          *(s.state.pos for s in snapshots), *(s.state.vel for s in snapshots),
                          *(s.state.torq for s in snapshots), *(s.feedback_sequence for s in snapshots),
                          *(s.feedback_age_s for s in snapshots)))

    def save_tail(self, output):
        if not self.tail:
            return
        fields = ("qd_rad_s", "command_ff_nm", "q_rad", "reported_vel_rad_s",
                  "feedback_nm", "sequence", "age_s")
        path = output.with_suffix(".last.csv")
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("time_s", "phase", "wait_s", "vx_m_s", "vy_m_s", "vz_m_s",
                             "wx_rad_s", "wy_rad_s", "wz_rad_s",
                             *(f"joint{i}_{field}" for field in fields for i in range(1, 7))))
            writer.writerows(self.tail)
        terminal_notice(f"DM 最后 {len(self.tail)} 批拖动记录 · {path}", flush=True)

    def verify_disabled(self, raw_motors, joints, exc_type, exc_value, traceback):
        # Called after the thermal guard closes but before bus.close. A disable
        # send alone does not establish that the controller received it.
        try:
            read_dm_batch(raw_motors, joints, False, time.monotonic() + MAX_SAMPLE_SECONDS)
        except (CallError, OSError, RuntimeError) as exc:
            self.postcheck = f"未确认六轴失能，请保持支撑 · {exc}"
            terminal_notice(self.postcheck, file=sys.stderr, flush=True)
            if exc_type is None:
                raise RuntimeError(self.postcheck) from exc
        else:
            self.postcheck = "已从新反馈确认六轴失能"
            terminal_notice(self.postcheck, flush=True)


def process_read_count():
    """Linux rchar includes all threads and file descriptors, not just the serial port."""
    try:
        raw = Path("/proc/self/io").read_bytes()
        return int(raw.splitlines()[0].split()[1]), len(raw)
    except (OSError, ValueError, IndexError):
        return None


def read_dm_batch(motors, joints, enabled, deadline, confirming_enable=False):
    """Wait for a coherent pose. Retry only status reads, never motion commands."""
    start = time.monotonic()
    if start >= deadline:
        raise RuntimeError(f"DM 整批反馈超时，发起查询前已超时 {(start - deadline)*1000:.1f} ms")
    poll = getattr(motors, "poll_feedback_once", None)
    previous = [m.get_state_snapshot() for m in motors]
    sequence = [s.feedback_sequence if s is not None else -1 for s in previous]
    initial = sequence.copy()
    awaiting_enable = set()
    samples = [None] * len(joints)
    received = [float("-inf")] * len(joints)
    requests = [0] * len(joints)
    polls = 0
    next_poll = start + DM_POLL_INTERVAL
    next_request = start
    io_start = None
    while time.monotonic() < deadline:
        now = time.monotonic()
        if poll is not None and now >= next_poll:
            # Drain pending serial data through the SDK's shared receive lock
            # before adding traffic if the background reader is behind.
            poll()
            polls += 1
            next_poll = time.monotonic() + DM_POLL_INTERVAL
        for i, (motor, joint) in enumerate(zip(motors, joints)):
            sample = motor.get_state_snapshot()
            if sample is None or sample.feedback_sequence <= sequence[i]:
                continue
            now = time.monotonic()
            if not 0 <= sample.feedback_age_s <= now - start:
                continue
            sequence[i] = sample.feedback_sequence
            if not check_dm_status(joint, sample.state, enabled, confirming_enable):
                awaiting_enable.add(joint.name)
                continue
            awaiting_enable.discard(joint.name)
            received[i] = now - sample.feedback_age_s
            samples[i] = sample
        now = time.monotonic()
        if now >= deadline:
            break
        if now - min(received) <= SAMPLE_PERIOD and not awaiting_enable:
            if isinstance(motors, DMFeedbackGroup):
                motors.last_wait = now - start
                motors.max_wait = max(motors.max_wait, motors.last_wait)
                motors.recoveries += int(max(requests) > 1)
            return samples, (min(received) + max(received)) / 2.

        if now >= next_request:
            if max(requests) == 1 and isinstance(motors, DMFeedbackGroup):
                io_start = process_read_count()
            for i, motor in enumerate(motors):
                # Refresh a healthy axis only when it would age out by the
                # next retry. Retain the original deadline across all retries.
                if now - received[i] < SAMPLE_PERIOD - DM_RETRY_INTERVAL and joints[i].name not in awaiting_enable:
                    continue
                if time.monotonic() >= deadline:
                    break
                motor.request_feedback()
                requests[i] += 1
            next_request = now + DM_RETRY_INTERVAL
            continue
        time.sleep(min(.0005, deadline - now))

    elapsed = (time.monotonic() - start) * 1000
    detail = (f"耗时 {elapsed:.1f} ms，预算 {(deadline-start)*1000:.1f} ms，主动收帧 {polls} 次，"
              f"J1–J6 查询次数 {requests}，序号增量 {[s - b for s, b in zip(sequence, initial)]}")
    if io_start is not None:
        io_end = process_read_count()
        if io_end is not None:
            # Subtract the bytes from our own first /proc read.
            detail += f"，补查期间进程额外读取 {io_end[0] - io_start[0] - io_start[1]} 字节"
    if awaiting_enable:
        raise RuntimeError(f"{', '.join(sorted(awaiting_enable))} 启动时未确认 DM 使能（{detail}）")
    missing = [j.name for j, sample in zip(joints, samples) if sample is None]
    reason = f"无新帧 {', '.join(missing)}" if missing else "六轴反馈未在时限内对齐"
    raise RuntimeError(f"DM 整批反馈超时，{reason}（{detail}）")


class DragPositionCheck:
    """Confirm suspect positions against a distinct sample before using them."""

    def __init__(self, model, previous_q, stamp):
        n = len(previous_q)
        self.lower, self.upper = feedback_limits(model, n)
        self.max_speed = model.velocityLimit[:n]
        self.previous_q = previous_q
        # Startup supplied the midpoint of a validated batch. Use a conservative
        # earliest sample time until we know the start of the next batch.
        self.previous_begin = stamp - MAX_SAMPLE_SECONDS / 2
        self.previous_stamp = stamp
        self.rechecked = []

    def implausible(self, i, value, *, elapsed=None):
        if elapsed is None:
            elapsed = time.monotonic() - self.previous_begin
        max_travel = self.max_speed[i] * elapsed + ZERO_FEEDBACK_TOLERANCE
        return not np.isfinite(value) or abs(value - self.previous_q[i]) > max_travel

    def crossed(self, i, value):
        return (value < self.lower[i] <= self.previous_q[i]
                or value > self.upper[i] >= self.previous_q[i])


def read_positions(motors, joints, *, enabled=False, timeout_ms=15, snapshots=None, drag_check=None,
                   confirming_enable=False):
    began = time.monotonic()
    deadline = began + MAX_SAMPLE_SECONDS
    if drag_check is not None:
        # Enabling waits for drive acknowledgements between the two batches.
        # The first enabled read retains its own full acquisition window.
        if not confirming_enable:
            deadline = min(deadline, drag_check.previous_stamp + MAX_SAMPLE_SECONDS)
        drag_check.rechecked.clear()

    if joints[0].vendor == "damiao":
        samples, stamp = read_dm_batch(motors, joints, enabled, deadline, confirming_enable)
        q = np.array([sample.state.pos for sample in samples])
        if drag_check is not None:
            drag_check.rechecked.extend(joints[i].name for i, value in enumerate(q)
                                        if drag_check.implausible(i, value) or drag_check.crossed(i, value))
            if drag_check.rechecked:
                # Recheck the whole pose on the same deadline, keeping the six
                # coordinates and their velocity timestamp from the same batch.
                samples, stamp = read_dm_batch(motors, joints, enabled, deadline)
                for i, sample in enumerate(samples):
                    value = sample.state.pos
                    if drag_check.implausible(i, value):
                        raise RuntimeError(f"{joints[i].name} 位置反馈复读仍异常（{q[i]:g} → {value:g} rad）")
                    q[i] = value
        if snapshots is not None:
            snapshots.extend(samples)
    else:
        q = read_rs_positions(motors, joints, enabled, deadline, timeout_ms, snapshots, drag_check)
        stamp = (began + time.monotonic()) / 2.
    if time.monotonic() > deadline:
        raise RuntimeError("关节位置读取超时")
    if not np.all(np.isfinite(q)):
        raise RuntimeError("关节位置反馈无效")
    if drag_check is not None:
        drag_check.previous_q = q
        drag_check.previous_begin = began
        drag_check.previous_stamp = stamp
    return q, stamp


def read_rs_positions(motors, joints, enabled, deadline, timeout_ms, snapshots, drag_check):
    def read_one(motor, joint):
        remaining_ms = int((deadline - time.monotonic()) * 1000)
        if remaining_ms < 1:
            raise RuntimeError("关节位置读取超时")
        try:
            value = motor.robstride_get_param_f32_host_id(
                0x7019, joint.feedback_id, min(timeout_ms, remaining_ms))
        except CallError as error:
            raise RuntimeError(f"读取 {joint.name} 的 RS mechPos 失败：{error}") from error
        return value, check_motor_status(motor, joint, enabled)

    positions = []
    for i, (motor, joint) in enumerate(zip(motors, joints)):
        value, snapshot = read_one(motor, joint)
        if drag_check is not None and (drag_check.implausible(i, value) or drag_check.crossed(i, value)):
            first = value
            value, snapshot = read_one(motor, joint)
            if drag_check.implausible(i, value):
                raise RuntimeError(f"{joint.name} 位置反馈复读仍异常（{first:g} → {value:g} rad）")
            drag_check.rechecked.append(joint.name)
        positions.append(value)
        if snapshots is not None:
            snapshots.append(snapshot)
        if time.monotonic() > deadline:
            raise RuntimeError("关节位置读取超时")
    return np.asarray(positions)


def tool_pose(model, data, frame_id, q):
    pin.forwardKinematics(model, data, q)
    return pin.updateFramePlacement(model, data, frame_id).copy()


def tool_elevation_deg(pose):
    # The RS gripper_end +X axis points from the wrist toward the fingertips.
    x, y, z = pose.rotation[:, 0]
    return np.degrees(np.arctan2(z, np.hypot(x, y)))


def brake_near_joint2_lower_limit(request, distance, speed, torque_limit):
    """Blend out torque toward the lower stop and oppose approaching velocity."""
    blend = np.clip(1. - distance / JOINT2_BRAKE_RANGE, 0., 1.)
    blend *= blend * (3. - 2. * blend)
    brake = np.clip(-BOUNDARY_DAMPING * speed, 0., torque_limit)
    return request + blend * max(0., brake - request)


def protect_drag_axes(torque, outside, q, qd, lower, limit, *, damping_only):
    """Keep in-range effort and block only outward task torque at a crossed stop.

    Bound the braking term as before. Do not drop an existing inward spring
    force and then reapply it when the encoder crosses back by one count.
    Gravity is computed separately and never projected here.
    """
    inward = np.where(q[outside] < lower[outside], 1., -1.)
    brake = np.clip(-BOUNDARY_DAMPING * inward * qd[outside], 0., limit)
    torque[outside] = inward * np.maximum(inward * torque[outside], brake)
    if damping_only:
        # Removing one component of a coupled Cartesian damper can remove
        # more braking power than the other axes absorb. Reduce only the
        # assisting components in that case. A spring may return stored energy.
        power = torque * qd
        if power.sum() > 0.:
            assisting = power > 0.
            torque[assisting] *= -power[~assisting].sum() / power[assisting].sum()


class HomeRequested(RuntimeError):
    """End hand guidance while the control and feedback channels are healthy."""


def feedback_limits(model, n):
    lower = model.lowerPositionLimit[:n].copy()
    upper = model.upperPositionLimit[:n].copy()
    # J2/J3 zero is the upper stop on DM and the lower stop on RS.
    for i in range(1, min(3, n)):
        if upper[i] == 0.:
            upper[i] += ZERO_FEEDBACK_TOLERANCE
        elif lower[i] == 0.:
            lower[i] -= ZERO_FEEDBACK_TOLERANCE
    return lower, upper


def check_limits(model, positions, *, measured, home_start=None):
    lower = model.lowerPositionLimit[:len(positions)]
    upper = model.upperPositionLimit[:len(positions)]
    if measured:
        lower, upper = feedback_limits(model, len(positions))
    nominal_lower = model.lowerPositionLimit[:len(positions)]
    if home_start is not None:
        # Only the side crossed at entry gets a bounded recovery corridor.
        lower = np.where(home_start < lower, nominal_lower - DM_HOME_ENTRY_MARGIN, lower)
        upper = np.where(home_start > upper, upper + DM_HOME_ENTRY_MARGIN, upper)
    invalid = np.flatnonzero(~((lower <= positions) & (positions <= upper)))
    if invalid.size:
        details = [f"{model.names[i + 1]}={np.degrees(positions[i]):.3f}°"
                   f"（允许 {np.degrees(lower[i]):.3f}° 至 {np.degrees(upper[i]):.3f}°）"
                   for i in invalid.tolist()]
        label = "实测位置" if measured else "目标"
        message = f"{label}超出限位：" + "，".join(details)
        raise RuntimeError(message)


def checked_hold_position(model, q, *, rs_guiding=False):
    if not rs_guiding:
        check_limits(model, q, measured=True)
    hold = np.clip(q, model.lowerPositionLimit[:len(q)], model.upperPositionLimit[:len(q)])
    check_limits(model, hold, measured=False)
    return hold


def checked_feedforward(model, data, q_model, damping, *, dragging=False, gravity_fn=None):
    gravity = (compute_generalized_gravity(model, q_model, data)[:len(damping)]
               if gravity_fn is None else gravity_fn(q_model))
    tau = gravity + damping
    limit = model.effortLimit[:len(tau)]
    if not np.all(np.isfinite(tau) & (np.abs(tau) <= limit)):
        if dragging and np.all(np.isfinite(tau)) and np.all(np.abs(gravity) <= limit):
            raise HomeRequested("拖动力矩叠加后超过 URDF 关节力矩限制")
        raise RuntimeError("前馈力矩无效或超出 URDF 关节力矩限制")
    return tau


class HandoverMonitor:
    """Measure travel and recent motion before allowing a transition to hand guidance."""

    def __init__(self, initial):
        self.j3 = initial[2]
        self.samples = deque()
        self.released_at = None
        self.reason_en = ""

    def update(self, stamp, q, released, *, velocity=None):
        self.samples.append((stamp, q[2:4].copy()))
        while len(self.samples) > 1 and stamp - self.samples[1][0] >= HANDOVER_WINDOW_S:
            self.samples.popleft()
        span = stamp - self.samples[0][0]
        delta = q[2] - self.j3
        if abs(delta) >= STARTUP_J3_TRAVEL_RAD:
            self.reason_en = f"J3 drifted {np.degrees(delta):+.2f}° during startup."
            return f"J3 启动偏移 {np.degrees(delta):+.2f}°"
        recent = q[2] - self.samples[0][1][0]
        if span >= HANDOVER_WINDOW_S and abs(recent) >= STARTUP_J3_WINDOW_RAD:
            self.reason_en = f"J3 moved {np.degrees(recent):+.2f}° in {span:.2f} s."
            return f"J3 在 {span:.2f} s 内移动 {np.degrees(recent):+.2f}°"
        if not released:
            return "ramp"
        if self.released_at is None:
            self.released_at = stamp
        elapsed = stamp - self.released_at
        if elapsed >= HANDOVER_OBSERVE_S and span >= HANDOVER_WINDOW_S:
            ranges = np.ptp([a for _, a in self.samples], axis=0)
            previous_stamp, previous = self.samples[-2]
            speed = (velocity[2:4] if velocity is not None
                     else (q[2:4] - previous) / (stamp - previous_stamp))
            if np.all(ranges <= HANDOVER_SPAN_RAD) and np.max(np.abs(speed)) <= .03:
                return "handover"
            if elapsed >= HANDOVER_TIMEOUT_S:
                self.reason_en = (f"J3/J4 still moving · range {np.degrees(ranges).round(2)}°"
                                  f" · speed {speed.round(3)} rad/s")
                return (f"J3/J4 未停稳，角度峰峰值 {np.degrees(ranges).round(2)}°，"
                        f"速度 {speed.round(3)} rad/s")
        return "observe"


@dataclass
class HeldStart:
    target: np.ndarray
    stamp: float
    reason: str


class StartupTrace:
    """Buffer startup and early guidance for both examples. Flush after motor cleanup."""

    def __init__(self):
        self.rows = []
        self.start = None
        self.previous = None

    def add(self, stamp, phase, q, fraction, kp, kd, gravity, command, snapshots, *, velocity=None):
        if self.start is None:
            self.start = stamp
        speed = [None, None]
        if velocity is not None:
            speed = velocity[2:4]
        elif self.previous is not None:
            last_stamp, last_angles = self.previous
            speed = (q[2:4] - last_angles) / (stamp - last_stamp)
        self.previous = stamp, q[2:4].copy()
        # Feedback was sampled BEFORE this row's MIT send. Do not treat FF as
        # measured torque or subtract it from a preceding feedback frame.
        values = []
        for i in (2, 3):
            snap = snapshots[i]
            values.extend((speed[i-2], kp[i], kd[i], gravity[i], command[i],
                           snap.state.torq, snap.feedback_age_s, snap.feedback_sequence))
        self.rows.append((stamp - self.start, phase, fraction, *q, *values))

    def save(self, path, gravity_model):
        if not self.rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = ("speed_rad_s", "kp", "kd", "gravity_nm", "command_ff_nm",
                  "feedback_nm", "feedback_age_s", "feedback_sequence")
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("time_s", "phase", "gravity_fraction",
                             *(f"q_joint{i}_rad" for i in range(1, 7)),
                             *(f"joint{i}_{field}" for i in (3, 4) for field in fields),
                             "gravity_model"))
            writer.writerows((*row, gravity_model) for row in self.rows)
        terminal_notice(f"启动记录已保存到 {path}", flush=True)


def engage(motors, joints, model, *, impedance=False, panel=None, gravity_fn=None, trace=None, base_kd=BASE_KD):
    data = model.createData()
    zeros = np.zeros(len(joints))
    rs_guiding = joints[0].vendor == "robstride"
    # Validate one fresh sample after mode negotiation, before enabling any drive.
    initial, initial_stamp = read_positions(motors, joints)
    if not rs_guiding:
        check_limits(model, initial, measured=True)
    checked_feedforward(model, data, pad_q_for_model(model, initial), zeros, gravity_fn=gravity_fn)
    if panel:
        panel.read()  # Detect a closed window before enabling any drive.
    for motor in motors:
        motor.enable()
        motor.send_mit(0., 0., 0., 0., 0.)
    # Renew status replies for the first drives after the last enable ACK.
    for motor in motors:
        motor.send_mit(0., 0., 0., 0., 0.)

    # The standard damping startup never pulls toward the pre-enable position.
    snapshots = [] if trace is not None or rs_guiding else None
    # Keep the existing encoder recheck for an impossible jump across enable.
    # A confirmed, stationary out-of-range angle is valid for RS guiding.
    before_enable = DragPositionCheck(model, initial, initial_stamp) if rs_guiding else None
    q, started = read_positions(motors, joints, enabled=True, snapshots=snapshots,
                                drag_check=before_enable, confirming_enable=True)
    hold = checked_hold_position(model, q, rs_guiding=rs_guiding)
    position_check = DragPositionCheck(model, q, started)
    if rs_guiding:
        motors.start(position_check, snapshots)
    stamp = started
    velocity = None
    monitor = HandoverMonitor(q)
    hold_kp = np.array([joint.kp for joint in joints])
    hold_kd = np.array([joint.kd for joint in joints])
    # An RS encoder outside the model is a support posture. Never use the
    # impedance ramp to pull that joint toward the projected command.
    spring_axes = np.ones(len(joints), dtype=bool)
    base = np.array(base_kd)
    release_start = None
    fault = None
    requested = False
    still_since = None
    last_q = q
    last_stamp = stamp
    while True:
        elapsed = stamp - started
        fraction = min(1., elapsed / HOLD_SECONDS)
        gain = fraction if impedance else 0.
        if impedance and fraction == 1.:
            if release_start is None:
                release_start = stamp
            gain = max(0., 1. - (stamp - release_start) / IMPEDANCE_RELEASE_SECONDS)
        kp = gain * hold_kp
        kd = np.maximum(gain * hold_kd, base * _apply_profile(elapsed / .25, TrajProfile.MIN_JERK, 0.))
        if fault is None:
            state = monitor.update(stamp, q, fraction == 1. and gain == 0., velocity=velocity)
            if state == "ramp" and release_start is not None:
                state = "release"
            if state not in ("ramp", "release", "observe", "handover"):
                # Latch the measured pose, never chase the old reference or auto-resume.
                fault = HeldStart(checked_hold_position(model, q, rs_guiding=rs_guiding), stamp, state)
                hold = fault.target
                # Measure drift from the actual pause posture even on passive
                # axes, where the projected command is not a position target.
                pause_pose = q.copy() if rs_guiding else hold
                initial_kp, initial_kd = kp, kd
                terminal_notice(f"启动暂停 · {state}。保持当前姿态，禁止拖动。留出回零路径后输入 q。", flush=True)
                if panel:
                    try:
                        panel.publish(phase="启动暂停 · " + state, phase_en="Startup paused · " + monitor.reason_en)
                    except OSError:
                        requested = True
        if rs_guiding:
            spring_axes &= ((q >= model.lowerPositionLimit[:len(q)])
                            & (q <= model.upperPositionLimit[:len(q)]))
        if fault is not None:
            progress = min(1., (stamp - fault.stamp) / .3)
            kp = initial_kp + progress * (hold_kp - initial_kp)
            kd = initial_kd + progress * (hold_kd - initial_kd)
            state = "startup_hold"
            if np.max(np.abs(pause_pose - q)) > TRACKING_TOLERANCE:
                raise RuntimeError("启动保护保持期间跟踪误差超过 3°")
            if rs_guiding and motors.exit_requested:
                requested = True
            if not requested:
                try:
                    requested = read_drag_command() == "q"
                    if panel:
                        panel.read()
                except (OSError, HomeRequested, KeyboardInterrupt):
                    requested = True
            stationary = (np.max(np.abs(velocity)) <= .03 if velocity is not None
                          else np.max(np.abs(q - last_q)) <= .03 * (stamp - last_stamp))
            settled = progress == 1. and fraction == 1. and stamp > last_stamp and stationary
            if not settled:
                still_since = None
            elif still_since is None:
                still_since = stamp
        kp[~spring_axes] = 0.
        tau = checked_feedforward(model, data, pad_q_for_model(model, q), zeros, gravity_fn=gravity_fn)
        command = fraction * tau
        if rs_guiding:
            motors.gravity_updated()
            motors.send(hold, kp, kd, command)
        else:
            for i, motor in enumerate(motors):
                motor.send_mit(float(hold[i]), 0., float(kp[i]), float(kd[i]), float(command[i]))
        if trace is not None and (fault is None or stamp - fault.stamp <= STARTUP_TRACE_AFTER_S):
            trace.add(stamp, state, q, fraction, kp, kd, command, command, snapshots, velocity=velocity)
        if fault is not None:
            if requested and still_since is not None and stamp - still_since >= RECOVERY_SETTLE_SECONDS:
                return HeldStart(hold, stamp, fault.reason)
        elif state == "handover":
            return q, stamp
        last_q, last_stamp = q, stamp
        if rs_guiding:
            frame = motors.next_feedback()
            q, next_stamp, snapshots, velocity = frame.q, frame.stamp, frame.snapshots, frame.velocity
        else:
            time.sleep(SAMPLE_PERIOD)
            snapshots = [] if trace is not None else None
            q, next_stamp = read_positions(motors, joints, enabled=True, drag_check=position_check,
                                           snapshots=snapshots)
            check_limits(model, q, measured=True)
        if not 0 < next_stamp - stamp <= MAX_SAMPLE_SECONDS:
            raise RuntimeError("启动期间位置采样间隔异常")
        stamp = next_stamp


def read_drag_command():
    if select.select([sys.stdin], [], [], 0)[0]:
        line = sys.stdin.readline()
        if not line:
            raise HomeRequested("终端输入已断开")
        return line.strip().lower()
    return None


def initial_tuning(args):
    if args.stiffness is None:
        return Tuning(None, np.asarray(args.gains, dtype=float), 0., 0., 0., args.torque_limit)
    return Tuning(np.asarray(args.stiffness, dtype=float), np.asarray(args.gains, dtype=float),
                  args.damping_ratio, getattr(args, "joint_stiffness", JOINT_STIFFNESS),
                  getattr(args, "joint_damping", JOINT_DAMPING), args.torque_limit)


def tuning_ceiling(initial, torque_max):
    defaults = DEFAULT_GAINS if initial.stiffness is None else (
        *DEFAULT_STIFFNESS, *DEFAULT_GAINS, 1., JOINT_STIFFNESS, JOINT_DAMPING)
    gain_caps = np.maximum(2. * np.asarray(defaults), initial.fields()[:-1])
    return np.append(gain_caps, torque_max)


def off_description(base_kd):
    return "重力补偿 + J3/J4 基础阻尼" if any(base_kd) else "仅重力补偿"


def support_limit(args):
    """Keep the bench's higher impedance ceiling out of protective damping."""
    if getattr(args, "isolated_bench", False):
        return min(args.torque_limit, MAX_UI_TORQUE_LIMIT)
    return args.torque_limit


def hand_guide(args, model, frame_id, motors, joints, initial_sample, impedance_log=None, panel=None,
               *, gravity_fn=None, trace=None, compensation=None):
    """Gravity plus tool damping or impedance and optional joint damping."""
    data = model.createData()
    timeout_ms = 30 if args.stiffness is not None else 15
    previous_q, previous_time = initial_sample
    away_from_zero = -1. if model.upperPositionLimit[1] == 0. else 1.
    rs_guiding = isinstance(motors, RSGuideStream)
    if rs_guiding:
        motors.stage("drag")
        position_check = motors.check
        zero = np.zeros(6)
        recent_q = deque([previous_q], maxlen=round(HANDOVER_WINDOW_S * FEEDBACK_HZ) + 1)
    else:
        position_check = DragPositionCheck(model, previous_q, previous_time)
    started = previous_time
    lower, upper = position_check.lower, position_check.upper
    outside = np.flatnonzero((previous_q < lower) | (previous_q > upper))
    supporting = bool(outside.size)
    # On RS the operator switch and the per-axis boundary brake are independent.
    # No motor enable/disable or spring reset is needed to cross a boundary.
    enabled = args.start_on and (rs_guiding or not supporting)
    boundary_axes = tuple(f"J{i + 1}" for i in outside) if rs_guiding else ()
    resume_damping = False
    reference = None
    joint_reference = None
    joint_enabled = args.joint_impedance
    joint_weight = float(joint_enabled)
    rebound = compensation.rebound if compensation is not None else None
    z_mobility = np.zeros(3) if rebound is not None else None
    label = "阻尼"
    damping_mode = args.damping_mode
    tuning = initial_tuning(args)
    ceiling = tuning_ceiling(tuning, args.ui_torque_max) if panel else None
    transition = None
    ack = 0
    message = PanelText("", "")
    last_display = -1.

    def spring_angles(q):
        # These are measured angles for torque control, never MIT position commands.
        if rs_guiding:
            return q.copy()
        return np.clip(q, model.lowerPositionLimit[:len(q)], model.upperPositionLimit[:len(q)])

    if args.stiffness is not None:
        label = "阻抗"
        # Keep a baseline for the CSV while OFF. Switching ON captures a fresh reference.
        reference = tool_pose(model, data, frame_id, pad_q_for_model(model, previous_q))
        joint_reference = spring_angles(previous_q)
        if joint_enabled:
            label = "末端及六关节阻抗"
        terminal_notice("已将当前末端位置和姿态设为弹簧参考。" if enabled else
              "开启阻抗时将以当时的末端位置和姿态为弹簧参考。", flush=True)
        terminal_notice(f"当前阻尼 {damping_mode}。停稳后输入 fixed 或 mass 可在同一弹簧点切换阻尼。"
              "输入 release 可在日志中标记松手时刻。", flush=True)
    last_print = previous_time - 1.
    peak_joint_speed = 0.
    ready_state = f"{label} ON" if enabled else f"{label} OFF，{off_description(args.base_kd)}"
    if rs_guiding:
        motors.record_mode(0., "startup", enabled, boundary_axes, previous_q)
        if boundary_axes:
            ready_state += f"，{'、'.join(boundary_axes)} 边界保护"
    elif supporting:
        ready_state = "越界支撑"
    mode = "隔离台架已就绪，禁止手拖" if getattr(args, "isolated_bench", False) else "手动拖动已就绪"
    switch_hint = "输入 on 或 off 切换" if rs_guiding else "静止时输入 off 或 on 并回车"
    terminal_notice(f"{mode}，{ready_state}。{switch_hint}。q 回车或 Ctrl+C 请求回零后失能。", flush=True)
    while True:
        if rs_guiding:
            frame = motors.next_feedback()
            q, stamp, snapshots = frame.q, frame.stamp, frame.snapshots
            recent_q.append(q)
        else:
            time.sleep(SAMPLE_PERIOD)
            snapshots = []
            q, stamp = read_positions(motors, joints, enabled=True, timeout_ms=timeout_ms, snapshots=snapshots,
                                      drag_check=position_check)
        dt = stamp - previous_time
        if not 0 < dt <= MAX_SAMPLE_SECONDS:
            raise RuntimeError(f"拖动反馈间隔异常（{dt:.3f} s）")
        qd = frame.velocity if rs_guiding else (q - previous_q) / dt
        outside = np.flatnonzero((q < lower) | (q > upper))
        boundary_changed = False
        if rs_guiding:
            axes = tuple(f"J{i + 1}" for i in outside) if outside.size else ()
            boundary_changed = axes != boundary_axes
            boundary_axes = axes
        elif outside.size and not supporting:
            # Only a previously active DM damper may resume. Never restore a
            # spring reference, arm a drive or carry intent across sessions.
            if enabled and reference is None and joints[0].vendor == "damiao":
                resume_damping = True
            enabled = False
            i = outside[0]
            terminal_notice(f"{joints[i].name}={np.degrees(q[i]):+.3f}° 超出模型范围，继续重力支撑与阻尼。", flush=True)
        elif supporting and not outside.size and not resume_damping:
            terminal_notice("已回到拖动范围。保持重力补偿，停稳后输入 on 可重新开启。", flush=True)
        supporting = bool(outside.size)
        previous_q, previous_time = q, stamp
        joint_speed = np.max(np.abs(qd))
        peak_joint_speed = max(peak_joint_speed, joint_speed)
        q_model = pad_q_for_model(model, q)
        jac = pin.computeFrameJacobian(model, data, q_model, frame_id,
                                       pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:, :len(q)]
        twist = jac @ qd
        raw_twist = twist.copy() if isinstance(motors, DMFeedbackGroup) else None
        speed = np.linalg.norm(twist[:3])
        spin = np.linalg.norm(twist[3:])
        # Subtract a small noise floor while preserving direction and continuity.
        for velocity, magnitude, floor in ((twist[:3], speed, .004), (twist[3:], spin, .025)):
            velocity *= 1. - floor / magnitude if magnitude > floor else 0.
        try:
            command = read_drag_command()
        except OSError as error:
            raise HomeRequested(f"终端输入失败：{error}") from error
        if command == "q":
            return
        if panel and transition is not None:
            origin, target, begin = transition
            fraction = min(1., stamp - begin)  # One second from old to new gains.
            if fraction == 1.:
                tuning = target
                transition = None
            else:
                tuning = origin.blend(target, fraction)
            args.torque_limit = tuning.torque_limit
        request = None
        if panel and command is None:
            try:
                request = panel.read()
            except OSError as exc:
                raise HomeRequested("调参窗口已关闭") from exc
            if request:
                ack = request["id"]
                command = request["action"]
        # Tuning still requires rest. A single count in 10 ms looks like
        # 0.038 rad/s, even when each encoder alternates between two bins.
        # Only ignore that jitter for edits, never filter the control velocity.
        editing = command in ("apply", "toggle_joints", "fixed", "mass")
        moving_for_edit = editing and (np.any(twist) or joint_speed > .03)
        if moving_for_edit and rs_guiding:
            moving_for_edit = np.any(np.ptp(tuple(recent_q), axis=0) > RS_COUNT_RAD)
        release_mark = False
        if resume_damping:
            # Process an OFF arriving on the first valid in-range sample before
            # calculating any tool torque. Boundary damping always takes priority.
            if command == "off":
                resume_damping = False
                message = PanelText("Automatic damping resume cancelled.", "已取消自动恢复阻尼。")
                terminal_notice(message.zh, flush=True)
            elif not supporting:
                enabled = True
                resume_damping = False
                message = PanelText("Back in range · Damping ON.", "已回到拖动范围，恢复阻尼 ON。")
                terminal_notice(message.zh, flush=True)
            elif command:
                message = PanelText("Return within limits or cancel with OFF.", "请回到拖动范围，或用 OFF 取消自动恢复。")
        elif command == "apply" and request is not None:
            if supporting or moving_for_edit:
                message = PanelText("Not applied · Stop within the allowed range and try again.",
                                    "未应用 · 请在拖动范围内停稳后重试")
            else:
                try:
                    target = Tuning.parse(request["values"], ceiling)
                    modes = ("fixed",) if reference is None else ("fixed", "mass")
                    if request["mode"] not in modes:
                        raise TuningError("Unknown damping mode.", "未知阻尼模式")
                    damping_mode = request["mode"]
                    if enabled:
                        # Tighten immediately. Only increases share the one-second gain ramp.
                        tuning.torque_limit = min(tuning.torque_limit, target.torque_limit)
                        transition = tuning, target, stamp
                        message = PanelText("Accepted · Gains will change over 1 s.",
                                            "已接受参数 · 增益在 1 秒内过渡到设定值")
                    else:
                        tuning = target
                        transition = None
                        message = PanelText("Settings saved · Still OFF. Turn on to use them.",
                                            "参数已更新 · 仍为 OFF，开启后生效")
                    args.torque_limit = tuning.torque_limit
                except TuningError as exc:
                    message = exc.notice
                except (ValueError, TypeError, KeyError) as exc:
                    message = PanelText("Not applied · Invalid settings.", f"未应用 · {exc}")
        elif command == "toggle_joints" and request is not None and joint_reference is not None:
            if not enabled or moving_for_edit:
                message = PanelText("Turn on impedance and stop moving before switching joint springs.",
                                    "请在阻抗 ON 且停稳后切换六轴关节弹簧")
            else:
                joint_enabled = not joint_enabled
                label = "末端及六关节阻抗" if joint_enabled else "阻抗"
                message = PanelText(f"Joint springs {'ON' if joint_enabled else 'OFF'} · Torque changes over 1 s.",
                                    f"六轴关节弹簧{'开启' if joint_enabled else '关闭'}，力矩在 1 秒内过渡")
        elif reference is not None and command in ("fixed", "mass"):
            if not enabled or moving_for_edit:
                terminal_notice("请在阻抗 ON 且停稳时切换阻尼。", flush=True)
            else:
                damping_mode = command
                terminal_notice(f"已选择 {damping_mode} 阻尼，沿用当前弹簧点。", flush=True)
        elif reference is not None and command == "release":
            release_mark = enabled
            message = (PanelText("Release marked.", "已标记松手。") if enabled else
                       PanelText("Impedance is off.", "当前阻抗未开启。"))
            terminal_notice(message.zh, flush=True)
        elif command in ("on", "off"):
            if not rs_guiding and supporting and command == "on":
                message = PanelText("Return the arm to the model range before enabling.",
                                    "请先将手臂带回模型范围，再开启。")
            elif not rs_guiding and (np.any(twist) or joint_speed > .03):
                message = PanelText("No change · Stop moving and try again.", "未切换 · 请先停稳后重试。")
            else:
                label_en = "Damping" if reference is None else ("Tool and joint impedance" if joint_enabled else "Impedance")
                message = PanelText(f"{label_en} {command.upper()}", f"{label} {command.upper()}")
                if reference is not None and command == "on" and not enabled:
                    reference = tool_pose(model, data, frame_id, q_model)
                    joint_reference = spring_angles(q)
                    message = PanelText(message.en + " · Current pose set as the spring reference.",
                                        message.zh + " · 已将当前位置和姿态设为新的弹簧参考。")
                enabled = command == "on"
            terminal_notice(message.zh, flush=True)
        elif command:
            terminal_notice("输入 on、off 或 q，再回车。", flush=True)
        if reference is not None:
            current = tool_pose(model, data, frame_id, q_model)
            error = cartesian_pose_error(current, reference)
        brake_delta = 0.
        spring = None
        estimate = None
        if rs_guiding and compensation is not None:
            if enabled:
                estimate = compensation.estimate(frame, time.monotonic(), dt, outside)
            else:
                compensation.off()
        active_gains = tuning.gains
        cycle_limit = support_limit(args) if supporting else args.torque_limit
        if supporting and not rs_guiding:
            task_torque = np.clip(-BOUNDARY_DAMPING * qd, -cycle_limit, cycle_limit)
        elif not enabled:
            task_torque = np.zeros(len(q))
        elif reference is None:
            task_torque = damping_torque_from_twist(jac, twist, active_gains, args.torque_limit)
        else:
            joint_weight += np.clip(float(joint_enabled) - joint_weight, -dt, dt)
            joint_error = joint_reference - q
            if damping_mode == "mass":
                try:
                    active_gains = effective_mass_damping(model, data, q_model, jac, tuning.stiffness,
                                                          tuning.ratio, 2. * tuning.gains, z_mobility=z_mobility)
                except ValueError as exc:
                    raise HomeRequested(f"等效质量阻尼不可用：{exc}") from exc
            if rebound is not None:
                active_gains = rebound.update(tuning, active_gains, error, twist, joint_error, qd,
                                              joint_weight, mass=damping_mode == "mass", estimate=estimate,
                                              z_mobility=z_mobility)
            joint_spring = joint_torque = None
            if joint_weight > 0.:
                # Use the same elastic torque for impedance and for deciding
                # whether friction should assist the return.
                joint_spring = joint_weight * tuning.joint_k * joint_error
                joint_damping = joint_weight * tuning.joint_d
                if rebound is not None:
                    joint_spring += rebound.trim
                    joint_damping = joint_damping + rebound.joint_d
                joint_torque = joint_spring - joint_damping * qd
            task_torque = impedance_torque_from_error(
                jac, error, twist, tuning.stiffness, active_gains, args.torque_limit,
                joint_torque=joint_torque, prioritize_orientation=True,
                priority_z_damping=rebound.diagonal_d if rebound is not None else 0.)
            if compensation is not None and compensation.return_friction:
                spring = jac.T @ (tuning.stiffness * error)
                if joint_spring is not None:
                    spring += joint_spring
        if estimate is not None:
            compensation.apply(estimate, task_torque, cycle_limit, spring=spring)
        if enabled and reference is not None and (rs_guiding or not supporting):
            before_brake = task_torque[1]
            task_torque[1] = away_from_zero * brake_near_joint2_lower_limit(
                away_from_zero * before_brake, away_from_zero * q[1], away_from_zero * qd[1], support_limit(args))
            brake_delta = task_torque[1] - before_brake
        if rs_guiding and supporting:
            before_boundary = task_torque[1]
            protect_drag_axes(task_torque, outside, q, qd, lower, cycle_limit,
                              damping_only=reference is None)
            brake_delta += task_torque[1] - before_boundary
        tau = checked_feedforward(model, data, q_model, task_torque, dragging=True, gravity_fn=gravity_fn)
        if rs_guiding:
            motors.gravity_updated()
            motors.send(zero, zero, args.base_kd, tau)
            if boundary_changed or command in ("on", "off"):
                source = "feedback"
                if command in ("on", "off"):
                    source = "panel" if request else "terminal"
                motors.record_mode(stamp - started, source, enabled, boundary_axes, q)
        else:
            for motor, torque, kd in zip(motors, tau, args.base_kd):
                motor.send_mit(0., 0., 0., kd, float(torque))
        phase = "boundary" if supporting else ("on" if enabled else "off")
        if isinstance(motors, DMFeedbackGroup):
            motors.record_drag(stamp - started, phase, qd, raw_twist, tau, snapshots)
        if trace is not None:
            trace.add(stamp, phase, q, 1., (0.,) * 6, args.base_kd, tau - task_torque, tau, snapshots,
                      velocity=qd if rs_guiding else None)
            if stamp - started >= STARTUP_TRACE_AFTER_S:
                trace = None
        peak_torque = np.max(np.abs(task_torque))
        detail = ""
        state = "越界支撑" if supporting and not rs_guiding else ("ON" if enabled else "OFF")
        display_due = panel is not None and (request is not None or boundary_changed
                                              or command in ("on", "off") or stamp - last_display >= .1)
        if impedance_log is not None or display_due:
            # The status frame is sampled before this cycle's MIT command.
            j3 = snapshots[2]
            measured = j3.state.torq if np.isfinite(j3.state.torq) else None
            position_mm = 1000 * np.linalg.norm(error[:3]) if reference is not None else None
            angle_deg = np.degrees(np.linalg.norm(error[3:])) if reference is not None else None
            at_limit = peak_torque >= cycle_limit * (1. - 1e-12)
            applied_d = active_gains if enabled else np.zeros(6)
            applied_weight = joint_weight if enabled else 0.
            if display_due:
                try:
                    panel.publish(state=state, boundary_axes=boundary_axes,
                                  resume_damping=resume_damping,
                                  cogging=compensation is not None and compensation.cogging,
                                  return_friction=compensation is not None and compensation.return_friction,
                                  return_joint_d_peak=float(rebound.joint_d.max()) if rebound is not None else None,
                                  base_damping=any(args.base_kd), mode=damping_mode, mm=position_mm, deg=angle_deg, speed=speed, spin=spin,
                                  torque=peak_torque, limited=bool(at_limit), values=tuning.fields(),
                                  active_d=applied_d.tolist(), ack=ack, message=message.zh, message_en=message.en,
                                  joints=joint_enabled, joint_weight=applied_weight,
                                  joint3_command=tau[2], joint3_feedback=measured)
                except OSError as exc:
                    raise HomeRequested("与调参窗口的连接已关闭") from exc
                last_display = stamp
        if impedance_log is not None:
            elevation = tool_elevation_deg(current)
            ref_elevation = tool_elevation_deg(reference)
            extra = (*compensation.ripple, *compensation.friction) if compensation is not None else ()
            if rebound is not None:
                extra += rebound.csv_values()
            try:
                impedance_log.writerow((stamp - started, int(enabled), position_mm, angle_deg,
                                        speed, spin, peak_torque, cycle_limit, int(at_limit),
                                        *error, *task_torque, elevation, ref_elevation, *q, *(tau - task_torque),
                                        qd[1], brake_delta, int(supporting), damping_mode,
                                        *applied_d, int(release_mark), *tuning.stiffness, tuning.ratio,
                                        tuning.joint_k * applied_weight,
                                        tuning.joint_d * applied_weight, *tuning.gains,
                                        tau[2], measured, j3.feedback_age_s, j3.feedback_sequence,
                                        ",".join(position_check.rechecked), args.gravity_model, *extra))
            except OSError as error:
                raise HomeRequested(f"阻抗日志写入失败：{error}") from error
            if enabled:
                detail = (f"  阻尼 {damping_mode}  参考偏差 {position_mm:.1f} mm、{angle_deg:.2f}°"
                          f"  夹爪仰角 {elevation:+.1f}°（参考 {ref_elevation:+.1f}°）"
                          + ("  已达力矩限幅" if at_limit else ""))
            if abs(brake_delta) > .001:
                detail += f"  joint2 近零位减速（{np.degrees(q[1]):.1f}°）"
        if stamp - last_print >= .5:
            if boundary_axes:
                state += f" · {'、'.join(boundary_axes)} 边界保护"
            visible = terminal_notice(f"{state}  末端 {speed:.3f} m/s、{spin:.3f} rad/s"
                  f"  关节峰值速度 {peak_joint_speed:.3f} rad/s"
                  f"  最大附加{label}力矩 {peak_torque:.3f} N·m{detail}", flush=True)
            if not visible:
                raise HomeRequested("终端输出已断开")
            last_print = stamp
            peak_joint_speed = 0.


def settle_before_home(model, motors, joints, torque_limit, *, gravity_fn=None):
    """Use only gravity and bounded opposing damping until a home entry is possible."""
    q, stamp = read_positions(motors, joints, enabled=True, timeout_ms=30)
    velocity = np.zeros_like(q)
    lower = model.lowerPositionLimit[:len(q)]
    upper = model.upperPositionLimit[:len(q)]
    data = model.createData()
    settled_since = None
    terminal_notice("准备回零，请保持可靠支撑。在允许范围内停稳后开始回零，再次 Ctrl+C 中止并失能。", flush=True)
    while True:
        excursion = np.max(np.maximum(lower - q, q - upper))
        if time.monotonic() - stamp > MAX_SAMPLE_SECONDS:
            raise RuntimeError("缓停反馈已过期")
        damping = np.clip(-BOUNDARY_DAMPING * velocity, -torque_limit, torque_limit)
        tau = checked_feedforward(model, data, pad_q_for_model(model, q), damping, gravity_fn=gravity_fn)
        for motor, torque, kd in zip(motors, tau, BASE_KD):
            motor.send_mit(0., 0., 0., kd, float(torque))
        if excursion <= DM_HOME_ENTRY_MARGIN and np.max(np.abs(velocity)) <= .03:
            if settled_since is None:
                settled_since = stamp
            elif stamp - settled_since >= RECOVERY_SETTLE_SECONDS:
                return q, stamp
        else:
            settled_since = None
        time.sleep(SAMPLE_PERIOD)
        next_q, next_stamp = read_positions(motors, joints, enabled=True, timeout_ms=30)
        dt = next_stamp - stamp
        if not 0 < dt <= MAX_SAMPLE_SECONDS:
            raise RuntimeError("缓停反馈间隔异常")
        velocity = (next_q - q) / dt
        q, stamp = next_q, next_stamp


class _RSGuidedReturn:
    """Run the same GuidedHome as example 9 on the six already-enabled RS motors."""

    def __init__(self, model, motors, joints, gravity_fn, rate, guard):
        self.model, self.data = model, model.createData()
        self.motors = motors
        self.kp = tuple(j.kp for j in joints)
        self.kd = tuple(j.kd for j in joints)
        self.zero = np.zeros(6)
        self.gravity_fn, self.rate = gravity_fn, rate
        self.guard = guard
        self.plan = None

    def update(self, frame):
        self.q, self.stamps = frame.q, frame.axis_stamps
        self.tau = checked_feedforward(self.model, self.data, pad_q_for_model(self.model, self.q),
                                       self.zero, gravity_fn=self.gravity_fn)
        self.motors.gravity_updated()

    def tick(self):
        frame = self.motors.poll_tick()
        if frame is not None:
            self.update(frame)
        return self.motors.wait_send()

    def write(self, target, *, support=False):
        kp, kd = (self.zero, BASE_KD) if support else (self.kp, self.kd)
        return self.motors.send(target, kp, kd, self.tau)

    def attempt(self):
        self.motors.stage("home")
        # Reuse the latest checked encoder batch. No mode change, register
        # sweep or replay of the previous Cartesian torque at handoff.
        self.update(self.motors.sample)
        start = checked_hold_position(self.model, self.q, rs_guiding=True)
        if np.max(np.abs(start - self.q)) > TRACKING_TOLERANCE:
            return "实测姿态与可保持位置相差超过 3°"
        if not self.guard.edge_clear(self.q, start):
            return "当前姿态无法接管到保持位置，模型检测到接触"
        self.plan = GuidedHome(start, self.rate, guard=self.guard)
        last = self.write(start)
        self.plan.written(last, self.q, self.stamps)
        while not self.plan.finished:
            now = self.tick()
            target = self.plan.reference if self.motors.waiting else self.plan.advance(now - last, self.q)
            if self.plan.issue:
                return self.plan.issue
            last = now
            self.plan.written(self.write(target), self.q, self.stamps)
        return self.plan.issue

    def recover(self):
        # Re-anchor once at the actual posture. Continue to refresh feedback
        # and gravity while the operator chooses retry or manual disable.
        self.motors.stage("recovery")
        self.update(self.motors.sample)
        held = checked_hold_position(self.model, self.q, rs_guiding=True)
        support = (np.max(np.abs(held - self.q)) > TRACKING_TOLERANCE
                   or not self.guard.edge_clear(self.q, held))
        self.write(held, support=support)

        def maintain():
            self.tick()
            if not support and np.max(np.abs(held - self.q)) > TRACKING_TOLERANCE:
                raise RuntimeError("回零暂停期间跟踪误差超过 3°")
            self.write(held, support=support)

        b601_exit.wait_for_retry(maintain, support=support, poll_seconds=0., notice=terminal_notice)

    def run(self, report):
        terminal_notice("正在回零，请让开回程并准备零位承托。Ctrl+C 可请求暂停。", flush=True)
        while True:
            self.plan = None
            report["home_attempts"] += 1
            try:
                issue = self.attempt()
            except KeyboardInterrupt:
                issue = "回零时收到 Ctrl+C"
            finally:
                report["home"] = self.plan.report() if self.plan is not None else None
            if not issue:
                report["home_confirmed"] = True
                terminal_notice("六轴回零已确认，准备失能。", flush=True)
                return
            report["home_issue"] = issue
            terminal_notice(issue, flush=True)
            self.recover()


def safe_home_after_drag(model, motors, joints, torque_limit=DEFAULT_IMPEDANCE_TORQUE_LIMIT, *,
                         gravity_fn=None, held=None, home_rate=GUIDED_RATE_HZ, report=None, home_guard=None):
    """Use the RS guided return, leaving DM's original hold and unload sequence intact."""
    if joints[0].vendor == "robstride":
        if report is None:
            report = {"home_attempts": 0}
        return _RSGuidedReturn(model, motors, joints, gravity_fn, home_rate, home_guard).run(report)
    if held is None:
        q, started = settle_before_home(model, motors, joints, torque_limit, gravity_fn=gravity_fn)
    else:
        # Continue from the latched target at full gains. Do not release into free drag.
        time.sleep(SAMPLE_PERIOD)
        q, started = read_positions(motors, joints, enabled=True)
        if not 0 < started - held.stamp <= MAX_SAMPLE_SECONDS:
            raise RuntimeError("启动保护回零反馈间隔异常")
    terminal_notice("正在回零，请让开路径。再次按 Ctrl+C 可中止并失能。", flush=True)
    data = model.createData()
    home_start = q.copy()
    check_limits(model, q, measured=True, home_start=home_start)
    start = held.target if held is not None else np.clip(q, model.lowerPositionLimit[:len(q)], model.upperPositionLimit[:len(q)])
    zero = np.zeros_like(start)
    check_limits(model, zero, measured=False)
    # Same timing law and 0.5 rad/s speed bound as the gravity examples.
    duration = max(1., 2 * np.max(np.abs(start)) / .5)
    stamp = started
    settled_since = None
    while True:
        elapsed = stamp - started
        gain = 1. if held is not None else min(1., elapsed / HOLD_SECONDS)
        progress = (elapsed - HOLD_SECONDS) / duration
        blend = _apply_profile(progress, TrajProfile.MIN_JERK, 0.)
        target = (1. - np.clip(blend, 0., 1.)) * start
        check_limits(model, q, measured=True, home_start=home_start)
        if np.max(np.abs(q - target)) > TRACKING_TOLERANCE:
            raise RuntimeError("回零跟踪误差超过 3°")
        tau = checked_feedforward(model, data, pad_q_for_model(model, q), zero, gravity_fn=gravity_fn)
        for motor, joint, position, torque, base in zip(motors, joints, target, tau, BASE_KD):
            motor.send_mit(float(position), 0., gain * joint.kp, max(base, gain * joint.kd), float(torque))

        if progress >= 1. and np.max(np.abs(q)) <= DM_HOME_TOLERANCE:
            if settled_since is None:
                settled_since = stamp
            elif stamp - settled_since >= .5:
                unload_at_home(model, data, motors, joints, home_start, q, stamp, gravity_fn=gravity_fn)
                return
        else:
            settled_since = None
        if elapsed > HOLD_SECONDS + duration + 3.:
            i = int(np.argmax(np.abs(q)))
            raise RuntimeError(f"回零到位超时，当前最大零位误差 {joints[i].name}={np.degrees(q[i]):+.3f}°"
                               "（六轴需在 ±0.5° 内持续 0.5 s）")
        time.sleep(SAMPLE_PERIOD)
        q, next_stamp = read_positions(motors, joints, enabled=True)
        if not 0 < next_stamp - stamp <= MAX_SAMPLE_SECONDS:
            raise RuntimeError("回零反馈间隔异常")
        stamp = next_stamp


def unload_at_home(model, data, motors, joints, home_start, q, stamp, *, gravity_fn=None):
    """Transfer the load to a support before the normal motor disable."""
    terminal_notice("已回零，请保持可靠支撑。保持 3 秒后用 2 秒逐步卸力。", flush=True)
    unload_after = stamp + HOME_SUPPORT_SECONDS
    gain = 1.
    while gain > 0.:
        time.sleep(SAMPLE_PERIOD)
        next_q, next_stamp = read_positions(motors, joints, enabled=True)
        dt = next_stamp - stamp
        if not 0 < dt <= MAX_SAMPLE_SECONDS:
            raise RuntimeError("零位卸力反馈间隔异常")
        speed = np.max(np.abs(next_q - q)) / dt
        q, stamp = next_q, next_stamp
        check_limits(model, q, measured=True, home_start=home_start)
        error = np.max(np.abs(q))
        if error > TRACKING_TOLERANCE:
            raise RuntimeError("零位卸力时跟踪误差超过 3°")
        if error > DM_HOME_TOLERANCE or speed > .03:
            if stamp >= unload_after:
                terminal_notice("检测到零位移动，正在恢复支撑。请确保机械臂有可靠支撑。", flush=True)
            gain = min(1., gain + dt / HOLD_SECONDS)
            unload_after = stamp + HOME_SUPPORT_SECONDS
        elif stamp >= unload_after:
            gain = max(0., gain - dt / UNLOAD_SECONDS)
        else:
            gain = min(1., gain + dt / HOLD_SECONDS)
        gravity = checked_feedforward(model, data, pad_q_for_model(model, q), np.zeros_like(q),
                                      gravity_fn=gravity_fn)
        for motor, joint, torque in zip(motors, joints, gravity):
            motor.send_mit(0., 0., gain * joint.kp, gain * joint.kd, float(gain * torque))
    terminal_notice("零位卸力完成，准备失能。", flush=True)


def run(args, cfg, model, frame_id, joints, output, *, gravity_fn=None, compensation=None):
    # Keep the live limit for boundary support and homing local to this session.
    args = copy(args)
    bench = getattr(args, "isolated_bench", False)
    args.gravity_model = getattr(args, "gravity_model", "dynamics")
    args.base_kd = getattr(args, "base_kd", BASE_KD)
    dm = joints[0].vendor == "damiao"
    phase = "连接及初始检查"
    log_file = None
    trace = None if args.preflight else StartupTrace()
    outcome = "正常结束"
    home_options = {}
    if not dm and not args.preflight:
        report = dict(home_attempts=0, home_confirmed=False, home_issue=None, home=None,
                      gravity_model=args.gravity_model, urdf_sha256=getattr(args, "urdf_sha256", None),
                      mit_profile_sha256=getattr(args, "mit_profile_sha256", None),
                      kp=[j.kp for j in joints], kd=[j.kd for j in joints])
        # Load the official geometry, including both fingers, before connecting.
        # The calibrated six-axis dynamics model does not include those meshes.
        home_options = dict(home_rate=getattr(args, "home_rate_hz", GUIDED_RATE_HZ), report=report,
                            home_guard=CollisionChecker(cfg["urdf_path"]))
    protection = None
    dm_group = rs_stream = None
    if not args.preflight:
        terminal_notice("请保持工作区净空，并为失能后的机械臂提供支撑。Ctrl+C 结束测试。", flush=True)
        if bench:
            terminal_notice("仅限隔离台架，禁止手拖。保持独立防坠，清空工作区和回零路径。退出或终端断开时会尝试回零。", flush=True)
        else:
            terminal_notice("请托稳至“手动拖动已就绪”，等待 J3、J4 停稳。拖动越界时继续重力支撑，输入 q 后准备回零。终端输入断开也会尝试回零。"
                      "请全程留出回零路径，准备好零位支撑。", flush=True)
    try:
        with ExitStack() as cleanup:
            panel = None
            if getattr(args, "ui", False) and not args.preflight:
                initial = initial_tuning(args)
                hardware = "DM" if dm else "RS"
                if bench:
                    hardware = "DM · 隔离台架禁止手拖 / Bench only"
                panel = cleanup.enter_context(open_panel(initial, tuning_ceiling(initial, args.ui_torque_max),
                                                         args.damping_mode, args.joint_impedance,
                                                         hardware=hardware))
            impedance_log = None
            if args.stiffness is not None and not args.preflight:
                log_file = cleanup.enter_context(output.open("x", newline="", encoding="utf-8"))
                impedance_log = csv.writer(log_file)
                extra_fields = (tuple(f"{term}_{j.name}_nm" for term in ("ripple", "friction") for j in joints)
                                if compensation is not None else ())
                if compensation is not None and compensation.rebound is not None:
                    extra_fields += compensation.rebound.CSV_FIELDS
                impedance_log.writerow(("time_s", "impedance_on", "position_error_mm", "orientation_error_deg",
                                        "speed_m_s", "spin_rad_s", "peak_task_nm", "torque_limit_nm", "at_limit",
                                        "error_x_m", "error_y_m", "error_z_m", "error_rx_rad", "error_ry_rad",
                                        "error_rz_rad", *(f"task_{j.name}_nm" for j in joints),
                                        "tool_elevation_deg", "ref_tool_elevation_deg",
                                        *(f"q_{j.name}_rad" for j in joints),
                                        *(f"gravity_{j.name}_nm" for j in joints),
                                        "joint2_speed_rad_s", "joint2_brake_delta_nm", "boundary_support",
                                        "damping_mode", *(f"damping_{axis}" for axis in ("x", "y", "z", "rx", "ry", "rz")),
                                        "release_mark", *(f"stiffness_{a}" for a in ("x", "y", "z", "rx", "ry", "rz")),
                                        "damping_ratio", "joint_stiffness", "joint_damping",
                                        *(f"fixed_gain_{a}" for a in ("x", "y", "z", "rx", "ry", "rz")),
                                        "command_joint3_nm", "feedback_joint3_nm", "feedback_joint3_age_s",
                                        "feedback_joint3_sequence", "position_recheck_joints", "gravity_model", *extra_fields))
                if not dm:
                    # ExitStack disables the motors and closes the bus before
                    # joining the disk writer, then closes the CSV file.
                    impedance_log = cleanup.enter_context(ImpedanceLog(impedance_log))
                terminal_notice(f"阻抗拖动日志：{output}", flush=True)
            channel = args.channel or cfg["channel"]
            bus = Controller.from_dm_serial(channel, 921600) if dm and channel.startswith("/dev/") else Controller(channel)
            cleanup.callback(bus.close)
            add_motor = bus.add_damiao_motor if dm else bus.add_robstride_motor
            motors = [add_motor(j.motor_id, j.feedback_id, j.model) for j in joints]
            if not dm and not hasattr(motors[0], "robstride_get_param_f32_host_id"):
                raise RuntimeError("本例需要 motorbridge 0.6.1 的 RS 指定 Host ID 读参接口")
            if (dm or not args.preflight) and any(not callable(getattr(m, "get_state_snapshot", None)) for m in motors):
                raise RuntimeError("需要 motorbridge 0.6.1 的 get_state_snapshot，请运行 uv sync --locked")
            if dm:
                dm_group = DMFeedbackGroup(motors, bus)
                motors = dm_group
                # Verify disabled state, temperature, pose and gravity before touching modes.
                snapshots = []
                q, _ = read_positions(motors, joints, snapshots=snapshots)
                check_limits(model, q, measured=True)
                checked_feedforward(model, model.createData(), pad_q_for_model(model, q),
                                    np.zeros(6), gravity_fn=gravity_fn)
                for joint, sample in zip(joints, snapshots):
                    hottest = max(sample.state.t_mos, sample.state.t_rotor)
                    if hottest >= cfg["temperatures"].return_zero_c:
                        raise RuntimeError(f"{joint.name} DM 温度 {hottest:.1f}°C 已达到回零阈值")
                terminal_notice("DM 六轴已失能，反馈 ID 与配置一致。", flush=True)
            if args.preflight:
                initial, _ = read_positions(motors, joints)
                if dm:
                    check_limits(model, initial, measured=True)
                samples = [initial]
                deadline = time.monotonic() + HOLD_SECONDS
                while time.monotonic() < deadline:
                    time.sleep(SAMPLE_PERIOD)
                    q, _ = read_positions(motors, joints)
                    if dm:
                        check_limits(model, q, measured=True)
                    samples.append(q)
                drift = np.max(np.ptp(samples, axis=0))
                terminal_notice(f"只读反馈，{len(samples)} 批，六轴角度 {np.degrees(samples[-1]).round(2)}°，"
                      f"最大峰峰值 {np.degrees(drift):.3f}°")
                gravity = checked_feedforward(model, model.createData(), pad_q_for_model(model, samples[-1]),
                                              np.zeros(len(joints)), gravity_fn=gravity_fn)
                terminal_notice(f"当前模型重力前馈 {gravity.round(3)} N·m（只读预估）")
                return
            motor_map = {joint.name: motor for joint, motor in zip(joints, motors)}
            # The SDK thermal return keeps its hardware gains.
            protection_joints = joints
            if not dm and getattr(args, "mit_profile_sha256", None):
                original = {j.name: j for j in cfg["joints"]}
                protection_joints = [original[j.name] for j in joints]
            protection = TemperatureProtection(protection_joints, motor_map, cfg["temperatures"])
            if dm:
                raw_group = DMFeedbackGroup(motors, bus)
                cleanup.push(lambda *exc: dm_group.verify_disabled(raw_group, joints, *exc))
            cleanup.callback(protection.close, disable_armed=True)
            protection.start()
            for motor in motors:
                with protection.command():
                    motor.ensure_mode(Mode.MIT, 1000)
            guarded = [GuidanceMotor(j, m, protection) for j, m in zip(joints, motors)]
            if dm:
                motors[:] = guarded
            else:
                motors = rs_stream = RSGuideStream(guarded, joints, bus, clock=time,
                                                   check_status=check_motor_status, max_age=MAX_SAMPLE_SECONDS)
            phase = "使能及重力补偿建立"
            with rs_stream.startup_interrupts() if rs_stream is not None else nullcontext():
                initial_sample = engage(motors, joints, model, impedance=args.stiffness is not None, panel=panel,
                                        gravity_fn=gravity_fn, trace=trace, base_kd=args.base_kd)
            if isinstance(initial_sample, HeldStart):
                phase = "启动暂停后回零"
                safe_home_after_drag(model, motors, joints, support_limit(args), gravity_fn=gravity_fn,
                                     held=initial_sample, **home_options)
                raise RuntimeError(f"{initial_sample.reason}，未进入拖动，已完成回零")
            home_phase = "回零"
            try:
                if rs_stream is not None and rs_stream.exit_requested:
                    raise KeyboardInterrupt
                phase = "隔离台架" if bench else "手动拖动"
                hand_guide(args, model, frame_id, motors, joints, initial_sample, impedance_log, panel,
                           gravity_fn=gravity_fn, trace=trace, compensation=compensation)
            except HomeRequested as error:
                home_phase = f"{phase}（{error}）→ 回零"
                terminal_notice(f"{error}。结束{phase}。", flush=True)
            except KeyboardInterrupt:
                home_phase = f"{phase}（Ctrl+C）→ 回零"
                terminal_notice(f"已停止{phase}。", flush=True)
            if protection.reason:
                raise RuntimeError(protection.reason)
            phase = home_phase
            if panel:
                try:
                    panel.publish(phase="正在准备回零", phase_en="Preparing to return home")
                except OSError:
                    pass  # Closing the panel is itself a request to return home.
            safe_home_after_drag(model, motors, joints, support_limit(args), gravity_fn=gravity_fn, **home_options)
        if protection and protection.reason:
            raise RuntimeError(protection.reason)
    except BaseException as error:
        outcome = str(error) or type(error).__name__
        if isinstance(error, Exception) and protection and protection.reason and outcome != protection.reason:
            # A thermal return can escalate while ExitStack waits for it.
            outcome = f"{protection.reason}（{outcome}）"
            raise RuntimeError(outcome) from error
        raise
    finally:
        if home_options:
            path = output.with_suffix(".home.json")
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                report.update(phase=phase, outcome=outcome)
                if compensation is not None:
                    report["guidance_compensation"] = compensation.report()
                if rs_stream is not None:
                    report["stream"] = rs_stream.report()
                    drag = report["stream"]["phases"].get("drag")
                    if drag and all(stat["mean_hz"] is not None for stat in drag.values()):
                        terminal_notice(f"拖动实测 · MIT 发送 {drag['send']['mean_hz']:.1f} Hz"
                                        f" · 六轴反馈 {drag['feedback']['mean_hz']:.1f} Hz"
                                        f" · 重力更新 {drag['gravity']['mean_hz']:.1f} Hz", flush=True)
                with path.open("x", encoding="utf-8") as status:
                    json.dump(report, status, ensure_ascii=False, allow_nan=False, indent=2)
                    status.write("\n")
                terminal_notice(f"回零记录 · {path}", flush=True)
            except (OSError, TypeError, ValueError) as error:
                terminal_notice(f"写入回零记录失败：{error}", file=sys.stderr)
        if trace is not None:
            try:
                trace.save(output if args.stiffness is None else output.with_name("startup_" + output.name),
                           args.gravity_model)
            except OSError as error:
                terminal_notice(f"写入启动记录失败：{error}", file=sys.stderr)
        if dm_group is not None and not args.preflight:
            summary = (f"DM 反馈 · 补查后恢复 {dm_group.recoveries} 批 · "
                       f"成功批次最长等待 {dm_group.max_wait*1000:.1f} ms")
            terminal_notice(summary, flush=True)
            try:
                with output.with_suffix(".feedback.txt").open("x", encoding="utf-8") as status:
                    print(summary, file=status)
                    print(f"{phase} · {outcome}", file=status)
                    if dm_group.postcheck:
                        print(dm_group.postcheck, file=status)
                dm_group.save_tail(output)
            except OSError as error:
                terminal_notice(f"写入 DM 反馈记录失败：{error}", file=sys.stderr)
        if log_file is not None:
            try:
                with output.with_suffix(".exit.txt").open("x", encoding="utf-8") as status:
                    print(f"{phase}：{outcome}", file=status)
            except OSError as error:
                terminal_notice(f"写入阻抗退出记录失败：{error}", file=sys.stderr)


def main(*, description=__doc__, hardware="rs", base_kd=BASE_KD, joint_stiffness=JOINT_STIFFNESS,
         joint_damping=JOINT_DAMPING, default_impedance_limit=DEFAULT_IMPEDANCE_TORQUE_LIMIT,
         tuned_impedance=False, **defaults):
    dm = hardware == "dm"
    dm12 = dm and defaults.get("impedance", False)
    label = hardware.upper()
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--impedance", action="store_true", help="手动拖动时增加末端位姿弹簧和阻尼")
    parser.add_argument("--ui", action=argparse.BooleanOptionalAction, default=True,
                        help="默认打开调参窗口，使用 --no-ui 仅在终端操作")
    parser.add_argument("--start-on", action="store_true", help=f"就绪后直接开启阻尼或阻抗，默认 OFF · {off_description(base_kd)}")
    if not defaults.get("impedance"):
        parser.add_argument("--startup-damping", action="store_true",
                            help="兼容旧命令，保留本案例默认基础阻尼设置")
    parser.add_argument("--damping-mode", choices=("fixed", "mass"),
                        help="阻抗启动时选择固定阻尼或末端等效质量阻尼")
    parser.add_argument("--damping-ratio", type=float, help="等效质量模式的目标阻尼比")
    parser.add_argument("--joint-impedance", action=argparse.BooleanOptionalAction, default=False, help="开启末端阻抗并叠加 joint1 至 joint6 各自的弹簧和阻尼")
    if dm:
        if dm12:
            profile = parser.add_mutually_exclusive_group()
            profile.add_argument("--isolated-bench", action="store_true",
                                 help="明确选择默认隔离台架，强制 OFF 启动，禁止手拖")
            profile.add_argument("--hand-guided", action="store_true",
                                 help="普通手拖，附加力矩初始 0.80 N·m，最高 1.50 N·m")
            parser.add_argument("--joint-stiffness", type=float,
                                help="本次六轴关节弹簧刚度，单位 N·m/rad，范围同面板")
            parser.add_argument("--joint-damping", type=float,
                                help="六轴关节弹簧的阻尼，单位 N·m·s/rad")
            parser.add_argument("--initial-torque-limit", type=float,
                                help="本次 UI 启动附加力矩限幅，不超过面板可调上限，单位 N·m")
        fit = parser.add_mutually_exclusive_group()
        fit.add_argument("--params", nargs="?", type=Path, metavar="NPZ",
                         help="指定 DM 辨识 NPZ。未指定路径时优先使用本机标定，否则使用仓库内置参数")
        fit.add_argument("--dm-urdf", action="store_true",
                         help="普通手拖改用原始 DM URDF，不加载辨识参数")
    else:
        gravity = parser.add_mutually_exclusive_group()
        gravity.add_argument("--urdf", type=Path, metavar="FILE",
                             help="指定 RS 扩展 URDF，覆盖本机 interactive.yaml 的模型和增益")
        gravity.add_argument("--params", type=Path, metavar="NPZ_OR_DIR",
                             help="使用案例 13 的 RS 两阶段融合 NPZ 或其目录，静态重力 + 动态惯量")
        gravity.add_argument("--gravity-npz", type=Path, metavar="FILE",
                             help="仅本次使用案例 13 生成的 RS 实机静态辨识 NPZ")
        gravity.add_argument("--gravity-model", choices=(*STATIC_RS_FITS, "dynamics"),
                             help="static-121 使用内置 121 姿态带偏置 NPZ，static 使用 112 姿态带偏置版，"
                                  "static-no-offset 使用 112 姿态无偏置版，dynamics 使用原动力学模型")
        gravity.add_argument("--identified-dynamics", nargs="?", type=Path, const=DEFAULT_RS_IDENTIFICATION,
                             metavar="YAML", help="沿用原动力学模型的重力项，可指定 joint_dynamics.yaml")
    parser.add_argument("--stiffness", nargs=6, type=float, metavar=("KX", "KY", "KZ", "KRX", "KRY", "KRZ"),
                        help="阻抗模式的平移刚度（N/m）和旋转刚度（N·m/rad）")
    parser.add_argument("--channel", help="覆盖配置中的通信接口")
    parser.add_argument("--gains", nargs=6, type=float, default=DEFAULT_GAINS,
                        metavar=("DX", "DY", "DZ", "DRX", "DRY", "DRZ"))
    parser.add_argument("--torque-limit", type=float, help=f"末端控制附加力矩限幅，阻抗默认 {default_impedance_limit:.2f} N·m，阻尼默认 0.25 N·m；在 UI 模式下指定可调最高值")
    parser.add_argument("--output", type=Path, help="CSV 文件路径，默认写入 logs/")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--preflight", action="store_true", help="连接设备，只读检查六轴反馈和重力前馈")
    checks.add_argument("--dry-run", action="store_true", help="检查配置和模型并打印试验参数")
    parser.set_defaults(base_kd=base_kd, initial_torque_limit=None, isolated_bench=False, **defaults)
    args = parser.parse_args()
    # Older commands without a profile used hand guidance. Require an explicit
    # choice before connecting a live drive with the higher bench limit.
    confirm_bench = dm12 and not (args.hand_guided or args.isolated_bench)
    if dm12:
        args.isolated_bench = not args.hand_guided
        if args.isolated_bench and args.dm_urdf:
            parser.error("隔离台架需要辨识参数，不能使用 --dm-urdf")
        if args.hand_guided:
            joint_stiffness, joint_damping = 2.5, JOINT_DAMPING
            default_impedance_limit = DEFAULT_IMPEDANCE_TORQUE_LIMIT
            if args.torque_limit is not None and not 0 < args.torque_limit <= MAX_UI_TORQUE_LIMIT:
                parser.error(f"--hand-guided 的 --torque-limit 须大于 0 且不超过 {MAX_UI_TORQUE_LIMIT:.2f} N·m")
    if not dm12 or args.joint_stiffness is None:
        args.joint_stiffness = joint_stiffness
    if not dm12 or args.joint_damping is None:
        args.joint_damping = joint_damping
    if args.joint_impedance:
        args.impedance = True
    if args.impedance and getattr(args, "startup_damping", False):
        parser.error("--startup-damping 仅适用于案例 11 的阻尼模式")
    if not args.impedance and (args.damping_mode is not None or args.damping_ratio is not None):
        parser.error("--damping-mode 和 --damping-ratio 仅适用于阻抗模式")
    args.damping_mode = args.damping_mode or "fixed"
    if args.damping_ratio is None:
        args.damping_ratio = DEFAULT_DAMPING_RATIO
    if not np.isfinite(args.damping_ratio) or args.damping_ratio <= 0:
        parser.error("--damping-ratio 必须为有限正值")
    default_limit = default_impedance_limit if args.impedance else .25
    if dm12 and not 0 <= args.joint_stiffness <= 2 * JOINT_STIFFNESS:
        parser.error(f"--joint-stiffness 须在 0 至 {2 * JOINT_STIFFNESS:g} 范围内")
    if not 0 <= args.joint_damping <= 2 * JOINT_DAMPING:
        parser.error(f"--joint-damping 须在 0 至 {2 * JOINT_DAMPING:g} 范围内")
    if args.initial_torque_limit is not None and not args.ui:
        parser.error("--initial-torque-limit 仅适用于 UI 模式")
    if args.isolated_bench and (not args.ui or args.start_on):
        parser.error("--isolated-bench 需要调参面板且必须以阻抗 OFF 启动")
    if args.ui:
        max_limit = DM12_BENCH_TORQUE_LIMIT if args.isolated_bench else MAX_UI_TORQUE_LIMIT
        args.ui_torque_max = max_limit if args.torque_limit is None else args.torque_limit
        if not 0 < args.ui_torque_max <= max_limit:
            parser.error(f"--ui 的 --torque-limit 须大于 0 且不超过 {max_limit:.2f} N·m")
        args.torque_limit = min(default_limit, args.ui_torque_max)
        if args.initial_torque_limit is not None:
            if not 0 < args.initial_torque_limit <= args.ui_torque_max:
                parser.error("--initial-torque-limit 须大于 0 且不超过面板上限")
            args.torque_limit = args.initial_torque_limit
    if args.torque_limit is None:
        args.torque_limit = default_limit
    if args.impedance:
        print(f"启动阻尼 {args.damping_mode} · mass 阻尼比 {args.damping_ratio:g} · 各轴阻尼上限为固定增益的 2 倍")
        if args.stiffness is None:
            args.stiffness = DEFAULT_STIFFNESS
        if not np.all(np.isfinite(args.stiffness)) or min(args.stiffness) < 0 or max(args.stiffness) == 0:
            parser.error("--stiffness 需要六个有限非负刚度，且至少一个为正")
    elif args.stiffness is not None:
        parser.error("--stiffness 仅适用于 --impedance 模式")
    if not np.all(np.isfinite(args.gains)) or min(args.gains) < 0 or max(args.gains) == 0:
        parser.error("--gains 需要六个有限非负值，且至少一个为正")
    if not np.isfinite(args.torque_limit) or args.torque_limit <= 0:
        parser.error("--torque-limit 必须为有限正值")

    cfg = load_cfg(f"rebotarm_{hardware}.yaml")
    model = load_robot_model(cfg["urdf_path"])
    joint_names = cfg["groups"]["arm"]["joints"]
    joints_by_name = {joint.name: joint for joint in cfg["joints"]}
    joints = [joints_by_name[name] for name in joint_names]
    args.home_rate_hz = GUIDED_RATE_HZ
    args.mit_profile_sha256 = args.urdf_sha256 = None
    profile_path = None
    gravity_fn = None
    compensation = None
    try:
        if dm:
            export = cfg["urdf_path"]
            args.gravity_model = "dm_urdf"
            if not args.dm_urdf:
                export = resolve_dm_params(args.params)
                model, gravity_fn = load_dm_guidance_model(model, export)
                args.gravity_model = "dm_bundled" if export == BUNDLED_DM_PARAMS else "dm_identified"
        else:
            if all(value is None for value in (args.urdf, args.params, args.gravity_npz,
                                               args.gravity_model, args.identified_dynamics)):
                args.urdf, profile_path = b601_interactive.guidance_pair(
                    cfg, local=LOCAL_RS_URDF, bundled=DEFAULT_RS_URDF)
            if args.urdf is not None:
                export = args.urdf.expanduser().resolve()
                if profile_path is None:
                    model, gravity_fn, kind, digest = load_rs_urdf(model, export)
                else:
                    # Use one verified pair for gravity, holding and ON-mode compensation.
                    dynamics = MotionDynamics(model, identified_urdf=export)
                    profile, args.mit_profile_sha256 = MITProfile.read(profile_path, dynamics, joints, GUIDED_RATE_HZ)
                    compensation = RSGuideCompensation(dynamics, profile,
                                                       tuned_impedance=tuned_impedance and args.impedance)
                    joints = [replace(j, kp=kp, kd=min(kd, MOTORS[j.model].wire_kd))
                              for j, kp, kd in zip(joints, profile.kp, profile.kd)]
                    model, gravity_fn = dynamics.model, dynamics.gravity
                    kind = (dynamics.urdf_kind or "rs").removeprefix("rs-")
                    digest = dynamics.urdf_sha256
                args.urdf_sha256 = digest
                args.gravity_model = f"urdf-{kind}-{digest[:12]}"
            else:
                export = args.identified_dynamics or DEFAULT_RS_IDENTIFICATION
                model = load_identified_rs_model(model, export)
                if args.params is not None:
                    export = args.params.expanduser().resolve()
                    model, gravity_fn, digest = load_fused_rs_model(model, export)
                    args.gravity_model = f"fused-{digest[:12]}"
                elif args.gravity_npz is not None:
                    args.gravity_npz = args.gravity_npz.expanduser().resolve()
                    gravity_fn, digest = load_custom_rs_gravity(model, args.gravity_npz)
                    args.gravity_model = f"custom-{digest[:12]}"
                else:
                    args.gravity_model = args.gravity_model or "dynamics"
                    if args.gravity_model != "dynamics":
                        gravity_fn = load_rs_static_gravity(model, args.gravity_model)
        if args.dry_run:
            zero_tau = checked_feedforward(model, model.createData(), pin.neutral(model), np.zeros(6),
                                           gravity_fn=gravity_fn)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError) as error:
        parser.error(f"{label} 辨识模型加载失败：{error}")
    print(f"{label} 动力学模型 · {export}")
    if not dm:
        source = (f"{profile_path} · {args.mit_profile_sha256[:12]}"
                  if profile_path is not None else "硬件配置")
        print(f"启动保持及回零 MIT 参数 · {source}")
        if compensation is not None:
            ripple = "启用" if compensation.cogging else "关闭"
            friction = "启用" if compensation.return_friction else "关闭"
            print(f"手拖 ON · 齿槽补偿{ripple} · 回弹摩擦补偿{friction} · OFF 和回零时关闭")
            if compensation.rebound is not None:
                j3, j4 = compensation.rebound.trim_peak
                if args.damping_mode == "mass":
                    print("mass 模式 · 斜向回弹按水平与垂直方向的耦合加强制动 · "
                          "关节弹簧开启时按 J3、J4 各自角差调节回拉和低速阻尼")
                print(f"关节弹簧开启时附加回拉峰值 J3 {j3:.3f}、J4 {j4:.3f} N·m")
        else:
            print("未选配套 MIT 参数，手拖齿槽与摩擦补偿关闭")
        print(f"回零 Kp {[j.kp for j in joints]} · Kd {[j.kd for j in joints]}")
        print(f"RS 流式反馈 · MIT 发送目标 {GUIDED_RATE_HZ:g} Hz · 反馈、重力与笛卡尔力矩更新目标 {FEEDBACK_HZ:g} Hz")
        print("六轴回零至 0°，实测均在 ±1° 内后失能。")
    if dm:
        if args.gravity_model == "dm_bundled":
            print("DM 内置参考辨识参数 · 原装空夹爪 · 请核对本机零位及配置")
        print("重力前馈 · DM 原始 URDF" if gravity_fn is None else
              "重力前馈 · DM 实机静态辨识 · 等效质量阻尼使用辨识惯量 · 摩擦前馈关闭")
    elif gravity_fn is None:
        print("重力前馈 · dynamics · 动力学模型重力项")
    elif args.urdf is not None:
        print(f"重力前馈 · {args.gravity_model} · 使用扩展 URDF 内嵌重力及偏置配置")
    elif args.params is not None:
        print(f"重力前馈 · {args.gravity_model} · Hopcan 内嵌静态重力 · 动态惯量用于等效质量阻尼 · 摩擦前馈关闭")
    elif args.gravity_npz is not None:
        print(f"重力前馈 · {args.gravity_model} · RS 自定义静态参数 · {args.gravity_npz}")
    else:
        fit_label = {"static": "112 姿态带偏置", "static-121": "121 姿态带偏置",
                 "static-no-offset": "112 姿态无偏置"}[args.gravity_model]
        print(f"重力前馈 · {args.gravity_model} · RS 空夹爪 {fit_label} · {STATIC_RS_FITS[args.gravity_model][0]}")
    if args.dry_run:
        print(f"零位重力前馈 {zero_tau.round(3)} N·m（离线预估）")
    frame_id = model.getFrameId(cfg["end_effector_frame"])
    vendor = "damiao" if dm else "robstride"
    if (get_arm_joint_count(model, frame_id) != 6 or len(joints) != 6
            or joint_names != list(model.names)[1:7] or joint_names[0] != "joint1"
            or any(joint.vendor != vendor for joint in joints)):
        parser.error(f"{label} 配置中的 arm 组必须与 URDF 的六个机械臂关节一致")
    if dm:
        # Damiao MIT frames encode Kd in [0, 5].
        joints = [replace(j, kd=min(j.kd, 5.)) for j in joints]
    mode_label = "隔离台架，禁止手拖" if args.isolated_bench else "手动拖动"
    print(f"{label} · {args.channel or cfg['channel']} · {mode_label}"
          f" · 阻尼 {list(args.gains)} · 限幅 {args.torque_limit:g} N·m")
    if not args.preflight:
        control = "阻抗" if args.impedance else "阻尼"
        print(f"就绪后{control} {'ON' if args.start_on else 'OFF · ' + off_description(args.base_kd)}")
        print(f"拖动基础阻尼 · J3 Kd {args.base_kd[2]:g} · J4 Kd {args.base_kd[3]:g} · ON/OFF 均保留")
    if args.impedance:
        print(f"笛卡尔阻抗 · 平移刚度 {list(args.stiffness[:3])} N/m"
              f" · 旋转刚度 {list(args.stiffness[3:])} N·m/rad")
    if args.ui and not args.preflight:
        print(f"UI 附加力矩限幅 · 启动 {args.torque_limit:.2f} N·m · 可调最高 {args.ui_torque_max:.2f} N·m")
    if args.joint_impedance:
        print(f"joint1 至 joint6 叠加关节阻抗 · 每轴刚度 {args.joint_stiffness:g} N·m/rad"
              f" · 每轴阻尼 {args.joint_damping:g} N·m·s/rad")
    if args.dry_run:
        return 0

    mode = "impedance" if args.impedance else "damping_startup"
    if args.joint_impedance:
        mode = "impedance_joint"
    mode += "_identified" if not dm and gravity_fn is None else f"_{args.gravity_model}"
    output = args.output or Path("logs") / f"{hardware}_cartesian_{mode}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    if not args.preflight and not sys.stdin.isatty():
        parser.error("请从现场交互终端启动手动拖动，以便输入 q 或按 Ctrl+C 退出")
    if confirm_bench and not args.preflight:
        try:
            choice = input("隔离台架禁止手拖。确认独立防坠、急停就绪、人员撤离且回零路径清空后输入 BENCH。"
                           "其他输入退出，普通手拖请使用 --hand-guided。\n")
        except (EOFError, KeyboardInterrupt, OSError):
            return 130
        if choice.strip() != "BENCH":
            print("已取消，未连接电机。")
            return 1
    if not args.preflight:
        if output.exists():
            parser.error(f"CSV 已存在：{output}")
        if args.impedance:
            output.parent.mkdir(parents=True, exist_ok=True)
    try:
        run(args, cfg, model, frame_id, joints, output, gravity_fn=gravity_fn, compensation=compensation)
    except KeyboardInterrupt:
        terminal_notice("测试已中断。", file=sys.stderr)
        return 130
    except (CallError, RuntimeError, OSError) as error:
        terminal_notice(f"测试结束：{error}", file=sys.stderr)
        return 1
    return 0
