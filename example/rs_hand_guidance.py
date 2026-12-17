"""Shared RS hand guidance and impedance controls for examples 11 and 12."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from copy import copy
import csv
import select
from datetime import datetime
from pathlib import Path
import sys
import time

import numpy as np
import pinocchio as pin
from motorbridge import CallError, Controller, Mode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reBotArm_control_py.impedance_panel import PanelText, Tuning, TuningError, open_panel
from reBotArm_control_py.actuator import load_cfg
from reBotArm_control_py.actuator.temperature import TemperatureProtection
from reBotArm_control_py.controllers.cartesian_damping import (
    cartesian_pose_error, damping_torque_from_twist,
    effective_mass_damping, impedance_torque_from_error,
)
from reBotArm_control_py.dynamics import compute_generalized_gravity
from reBotArm_control_py.dynamics.rs_urdf import LOCAL_RS_URDF, load_rs_urdf
from reBotArm_control_py.dynamics.hopcan_rs import load_fused_rs_model
from reBotArm_control_py.dynamics.identified_rs import DEFAULT_RS_IDENTIFICATION, load_identified_rs_model
from reBotArm_control_py.dynamics.static_rs import STATIC_RS_FITS, load_custom_rs_gravity, load_rs_static_gravity
from reBotArm_control_py.kinematics import get_arm_joint_count, load_robot_model, pad_q_for_model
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
SAMPLE_PERIOD = 0.02
MAX_SAMPLE_SECONDS = 0.10
ZERO_FEEDBACK_TOLERANCE = np.deg2rad(0.2)
HOME_ENTRY_MARGIN = np.deg2rad(0.5)
RECOVERY_SETTLE_SECONDS = .2
HOME_SUPPORT_SECONDS = 3.
UNLOAD_SECONDS = 2.
HOME_TOLERANCE = np.deg2rad(0.5)
TRACKING_TOLERANCE = np.deg2rad(3.0)
DEFAULT_GAINS = (8., 8., 8., .5, .5, .5)
DEFAULT_DAMPING_RATIO = .7
DEFAULT_IMPEDANCE_TORQUE_LIMIT = .80  # N·m per arm joint
MAX_UI_TORQUE_LIMIT = 1.50
DEFAULT_STIFFNESS = (45., 45., 45., 2., 2., 2.)
JOINT_STIFFNESS = 2.0  # N·m/rad, per arm joint
JOINT_DAMPING = 0.08  # N·m·s/rad
JOINT2_BRAKE_RANGE = np.deg2rad(12.)
BOUNDARY_DAMPING = .4  # N·m·s/rad


class GuidanceMotor:
    """Serialize example commands and mechPos reads with the SDK thermal return."""

    def __init__(self, joint, motor, protection):
        self.name = joint.name
        self.motor = motor
        self.protection = protection
        self.get_state_snapshot = motor.get_state_snapshot
        self.robstride_get_fault_report = motor.robstride_get_fault_report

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
        if snapshot is None or not 0 <= snapshot.feedback_age_s <= MAX_SAMPLE_SECONDS:
            raise RuntimeError(f"{joint.name} 缺少新鲜的 RS 状态反馈")
        if snapshot.state.status_code != 2:
            raise RuntimeError(f"{joint.name} 已退出 RS 运行状态（{snapshot.state.status_code}）")
    return snapshot


class DragPositionCheck:
    """Confirm suspect mechPos samples against a fresh read before using them."""

    def __init__(self, model, previous_q, stamp):
        n = len(previous_q)
        self.lower = feedback_lower_limit(model, n)
        self.upper = model.upperPositionLimit[:n]
        self.max_speed = model.velocityLimit[:n]
        self.previous_q = previous_q
        # Startup supplied the midpoint of a validated batch. Use a conservative
        # earliest sample time until we know the start of the next batch.
        self.previous_begin = stamp - MAX_SAMPLE_SECONDS / 2
        self.previous_stamp = stamp
        self.rechecked = []

    def implausible(self, i, value):
        elapsed = time.monotonic() - self.previous_begin
        max_travel = self.max_speed[i] * elapsed + ZERO_FEEDBACK_TOLERANCE
        return not np.isfinite(value) or abs(value - self.previous_q[i]) > max_travel

    def crossed(self, i, value):
        return (value < self.lower[i] <= self.previous_q[i]
                or value > self.upper[i] >= self.previous_q[i])


def read_positions(motors, joints, *, enabled=False, timeout_ms=15, snapshots=None, drag_check=None):
    began = time.monotonic()
    deadline = began + MAX_SAMPLE_SECONDS
    if drag_check is not None:
        deadline = min(deadline, drag_check.previous_stamp + MAX_SAMPLE_SECONDS)
        drag_check.rechecked.clear()

    def read_one(motor, joint):
        remaining_ms = int((deadline - time.monotonic()) * 1000)
        if remaining_ms < 1:
            raise RuntimeError("RS 位置读取超时")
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
            raise RuntimeError("RS 位置读取超时")
    ended = time.monotonic()
    q = np.asarray(positions)
    if not np.all(np.isfinite(q)):
        raise RuntimeError("RS 返回了无效位置")
    stamp = (began + ended) / 2.0
    if drag_check is not None:
        drag_check.previous_q = q
        drag_check.previous_begin = began
        drag_check.previous_stamp = stamp
    return q, stamp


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


class HomeRequested(RuntimeError):
    """End hand guidance while the control and feedback channels are healthy."""


def feedback_lower_limit(model, n):
    lower = model.lowerPositionLimit[:n].copy()
    lower[1:3] -= ZERO_FEEDBACK_TOLERANCE
    return lower


def check_limits(model, positions, *, measured, home_start=None):
    lower = model.lowerPositionLimit[:len(positions)]
    if measured:
        lower = feedback_lower_limit(model, len(positions))
    upper = model.upperPositionLimit[:len(positions)]
    nominal_lower = model.lowerPositionLimit[:len(positions)]
    if home_start is not None:
        # Only the side crossed at entry gets a bounded recovery corridor.
        lower = np.where(home_start < lower, nominal_lower - HOME_ENTRY_MARGIN, lower)
        upper = np.where(home_start > upper, upper + HOME_ENTRY_MARGIN, upper)
    invalid = np.flatnonzero(~((lower <= positions) & (positions <= upper)))
    if invalid.size:
        details = [f"{model.names[i + 1]}={np.degrees(positions[i]):.3f}°"
                   f"（允许 {np.degrees(lower[i]):.3f}° 至 {np.degrees(upper[i]):.3f}°）"
                   for i in invalid.tolist()]
        label = "实测位置" if measured else "目标"
        message = f"{label}超出限位：" + "，".join(details)
        raise RuntimeError(message)


def checked_hold_position(model, q):
    check_limits(model, q, measured=True)
    hold = np.maximum(q, model.lowerPositionLimit[:len(q)])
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

    def update(self, stamp, q, released):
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
            speed = (q[2:4] - previous) / (stamp - previous_stamp)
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

    def add(self, stamp, phase, q, fraction, kp, kd, gravity, command, snapshots):
        if self.start is None:
            self.start = stamp
        speed = [None, None]
        if self.previous is not None:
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
        print(f"启动记录已保存到 {path}", flush=True)


def engage(motors, joints, model, *, impedance=False, panel=None, gravity_fn=None, trace=None):
    data = model.createData()
    zeros = np.zeros(len(joints))
    # Validate one fresh sample after mode negotiation, before enabling any drive.
    initial, _ = read_positions(motors, joints)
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
    snapshots = [] if trace is not None else None
    q, started = read_positions(motors, joints, enabled=True, snapshots=snapshots)
    hold = checked_hold_position(model, q)
    position_check = DragPositionCheck(model, q, started)
    stamp = started
    monitor = HandoverMonitor(q)
    hold_kp = np.array([joint.kp for joint in joints])
    hold_kd = np.array([joint.kd for joint in joints])
    base = np.array(BASE_KD)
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
            state = monitor.update(stamp, q, fraction == 1. and gain == 0.)
            if state == "ramp" and release_start is not None:
                state = "release"
            if state not in ("ramp", "release", "observe", "handover"):
                # Latch the measured pose, never chase the old reference or auto-resume.
                fault = HeldStart(checked_hold_position(model, q), stamp, state)
                hold = fault.target
                initial_kp, initial_kd = kp, kd
                print(f"启动暂停 · {state}。保持当前姿态，禁止拖动。留出回零路径后输入 q。", flush=True)
                if panel:
                    try:
                        panel.publish(phase="启动暂停 · " + state, phase_en="Startup paused · " + monitor.reason_en)
                    except OSError:
                        requested = True
        if fault is not None:
            progress = min(1., (stamp - fault.stamp) / .3)
            kp = initial_kp + progress * (hold_kp - initial_kp)
            kd = initial_kd + progress * (hold_kd - initial_kd)
            state = "startup_hold"
            if np.max(np.abs(hold - q)) > TRACKING_TOLERANCE:
                raise RuntimeError("启动保护保持期间跟踪误差超过 3°")
            if not requested:
                try:
                    requested = read_drag_command() == "q"
                    if panel:
                        panel.read()
                except (OSError, HomeRequested, KeyboardInterrupt):
                    requested = True
            settled = (progress == 1. and fraction == 1. and stamp > last_stamp and
                       np.max(np.abs(q - last_q)) <= .03 * (stamp - last_stamp))
            if not settled:
                still_since = None
            elif still_since is None:
                still_since = stamp
        tau = checked_feedforward(model, data, pad_q_for_model(model, q), zeros, gravity_fn=gravity_fn)
        command = fraction * tau
        for i, motor in enumerate(motors):
            motor.send_mit(float(hold[i]), 0., float(kp[i]), float(kd[i]), float(command[i]))
        if trace is not None and (fault is None or stamp - fault.stamp <= STARTUP_TRACE_AFTER_S):
            trace.add(stamp, state, q, fraction, kp, kd, command, command, snapshots)
        if fault is not None:
            if requested and still_since is not None and stamp - still_since >= RECOVERY_SETTLE_SECONDS:
                return HeldStart(hold, stamp, fault.reason)
        elif state == "handover":
            return q, stamp
        last_q, last_stamp = q, stamp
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
                  args.damping_ratio, JOINT_STIFFNESS, JOINT_DAMPING, args.torque_limit)


def tuning_ceiling(initial, torque_max):
    defaults = DEFAULT_GAINS if initial.stiffness is None else (
        *DEFAULT_STIFFNESS, *DEFAULT_GAINS, 1., JOINT_STIFFNESS, JOINT_DAMPING)
    gain_caps = np.maximum(2. * np.asarray(defaults), initial.fields()[:-1])
    return np.append(gain_caps, torque_max)


def hand_guide(args, model, frame_id, motors, joints, initial_sample, impedance_log=None, panel=None,
               *, gravity_fn=None, trace=None):
    """Gravity plus tool damping or impedance, with persistent J3/J4 velocity damping."""
    data = model.createData()
    timeout_ms = 30 if args.stiffness is not None else 15
    previous_q, previous_time = initial_sample
    position_check = DragPositionCheck(model, previous_q, previous_time)
    started = previous_time
    lower, upper = position_check.lower, position_check.upper
    supporting = bool(np.any((previous_q < lower) | (previous_q > upper)))
    enabled = args.start_on and not supporting
    reference = None
    joint_reference = None
    joint_enabled = args.joint_impedance
    joint_weight = float(joint_enabled)
    label = "阻尼"
    damping_mode = args.damping_mode
    tuning = initial_tuning(args)
    ceiling = tuning_ceiling(tuning, args.ui_torque_max) if panel else None
    transition = None
    ack = 0
    message = PanelText("", "")
    last_display = -1.
    if args.stiffness is not None:
        label = "阻抗"
        # Keep a baseline for the CSV while OFF. Switching ON captures a fresh reference.
        reference = tool_pose(model, data, frame_id, pad_q_for_model(model, previous_q))
        joint_reference = np.maximum(previous_q, model.lowerPositionLimit[:len(previous_q)])
        if joint_enabled:
            label = "末端及六关节阻抗"
        print("已将当前末端位置和姿态设为弹簧参考。" if enabled else
              "开启阻抗时将以当时的末端位置和姿态为弹簧参考。", flush=True)
        print(f"当前阻尼 {damping_mode}。停稳后输入 fixed 或 mass 可在同一弹簧点切换阻尼。"
              "输入 release 可在日志中标记松手时刻。", flush=True)
    last_print = previous_time - 1.
    peak_joint_speed = 0.
    ready_state = "越界支撑" if supporting else (f"{label} ON" if enabled else f"{label} OFF，重力补偿 + J3/J4 基础阻尼")
    print(f"手动拖动已就绪，{ready_state}。静止时输入 off 或 on 并回车。q 回车或 Ctrl+C 将自动回零后失能。", flush=True)
    while True:
        time.sleep(SAMPLE_PERIOD)
        snapshots = [] if impedance_log is not None or panel is not None or trace is not None else None
        q, stamp = read_positions(motors, joints, enabled=True, timeout_ms=timeout_ms, snapshots=snapshots,
                                  drag_check=position_check)
        dt = stamp - previous_time
        if not 0 < dt <= MAX_SAMPLE_SECONDS:
            raise RuntimeError(f"拖动反馈间隔异常（{dt:.3f} s）")
        qd = (q - previous_q) / dt
        outside = np.flatnonzero((q < lower) | (q > upper))
        if outside.size and not supporting:
            enabled = False
            i = outside[0]
            print(f"{joints[i].name}={np.degrees(q[i]):+.3f}° 超出模型范围，继续重力支撑与阻尼。", flush=True)
        elif supporting and not outside.size:
            print("已回到拖动范围。保持重力补偿，停稳后输入 on 可重新开启。", flush=True)
        supporting = bool(outside.size)
        previous_q, previous_time = q, stamp
        joint_speed = np.max(np.abs(qd))
        peak_joint_speed = max(peak_joint_speed, joint_speed)
        q_model = pad_q_for_model(model, q)
        jac = pin.computeFrameJacobian(model, data, q_model, frame_id,
                                       pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:, :len(q)]
        twist = jac @ qd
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
        release_mark = False
        if command == "apply" and request is not None:
            if supporting or np.any(twist) or joint_speed > .03:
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
            if not enabled or np.any(twist) or joint_speed > .03:
                message = PanelText("Turn on impedance and stop moving before switching joint springs.",
                                    "请在阻抗 ON 且停稳后切换六轴关节弹簧")
            else:
                joint_enabled = not joint_enabled
                label = "末端及六关节阻抗" if joint_enabled else "阻抗"
                message = PanelText(f"Joint springs {'ON' if joint_enabled else 'OFF'} · Torque changes over 1 s.",
                                    f"六轴关节弹簧{'开启' if joint_enabled else '关闭'}，力矩在 1 秒内过渡")
        elif reference is not None and command in ("fixed", "mass"):
            if not enabled or np.any(twist) or joint_speed > .03:
                print("请在阻抗 ON 且停稳时切换阻尼。", flush=True)
            else:
                damping_mode = command
                print(f"已选择 {damping_mode} 阻尼，沿用当前弹簧点。", flush=True)
        elif reference is not None and command == "release":
            release_mark = enabled
            message = (PanelText("Release marked.", "已标记松手。") if enabled else
                       PanelText("Impedance is off.", "当前阻抗未开启。"))
            print(message.zh, flush=True)
        elif command in ("on", "off"):
            if supporting and command == "on":
                message = PanelText("Return the arm to the model range before enabling.",
                                    "请先将手臂带回模型范围，再开启。")
            elif np.any(twist) or joint_speed > .03:
                message = PanelText("No change · Stop moving and try again.", "未切换 · 请先停稳后重试。")
            else:
                label_en = "Damping" if reference is None else ("Tool and joint impedance" if joint_enabled else "Impedance")
                message = PanelText(f"{label_en} {command.upper()}", f"{label} {command.upper()}")
                if reference is not None and command == "on" and not enabled:
                    reference = tool_pose(model, data, frame_id, q_model)
                    if joint_reference is not None:
                        joint_reference = np.maximum(q, model.lowerPositionLimit[:len(q)])
                    message = PanelText(message.en + " · Current pose set as the spring reference.",
                                        message.zh + " · 已将当前位置和姿态设为新的弹簧参考。")
                enabled = command == "on"
            print(message.zh, flush=True)
        elif command:
            print("输入 on、off 或 q，再回车。", flush=True)
        if reference is not None:
            current = tool_pose(model, data, frame_id, q_model)
            error = cartesian_pose_error(current, reference)
        brake_delta = 0.
        active_gains = tuning.gains
        if supporting:
            task_torque = np.clip(-BOUNDARY_DAMPING * qd, -args.torque_limit, args.torque_limit)
        elif not enabled:
            task_torque = np.zeros(len(q))
        elif reference is None:
            task_torque = damping_torque_from_twist(jac, twist, active_gains, args.torque_limit)
        else:
            joint_torque = None
            joint_weight += np.clip(float(joint_enabled) - joint_weight, -dt, dt)
            if joint_reference is not None and joint_weight > 0.:
                joint_torque = joint_weight * (tuning.joint_k * (joint_reference - q) - tuning.joint_d * qd)
            if damping_mode == "mass":
                try:
                    active_gains = effective_mass_damping(model, data, q_model, jac, tuning.stiffness,
                                                          tuning.ratio, 2. * tuning.gains)
                except ValueError as exc:
                    raise HomeRequested(f"等效质量阻尼不可用：{exc}") from exc
            task_torque = impedance_torque_from_error(jac, error, twist, tuning.stiffness, active_gains, args.torque_limit,
                                                     joint_torque=joint_torque, prioritize_orientation=True)
            before_brake = task_torque[1]
            task_torque[1] = brake_near_joint2_lower_limit(
                before_brake, q[1] - model.lowerPositionLimit[1], qd[1], args.torque_limit)
            brake_delta = task_torque[1] - before_brake
        tau = checked_feedforward(model, data, q_model, task_torque, dragging=True, gravity_fn=gravity_fn)
        for motor, torque, kd in zip(motors, tau, BASE_KD):
            motor.send_mit(0., 0., 0., kd, float(torque))
        if trace is not None:
            phase = "boundary" if supporting else ("on" if enabled else "off")
            trace.add(stamp, phase, q, 1., (0.,) * 6, BASE_KD, tau - task_torque, tau, snapshots)
            if stamp - started >= STARTUP_TRACE_AFTER_S:
                trace = None
        peak_torque = np.max(np.abs(task_torque))
        detail = ""
        display_due = panel is not None and (request is not None or stamp - last_display >= .1)
        if impedance_log is not None or display_due:
            # The status frame is sampled before this cycle's MIT command.
            j3 = snapshots[2]
            measured = j3.state.torq if np.isfinite(j3.state.torq) else None
            position_mm = 1000 * np.linalg.norm(error[:3]) if reference is not None else None
            angle_deg = np.degrees(np.linalg.norm(error[3:])) if reference is not None else None
            at_limit = peak_torque >= args.torque_limit * (1. - 1e-12)
            applied_d = active_gains if enabled else np.zeros(6)
            applied_weight = joint_weight if enabled else 0.
            if display_due:
                try:
                    panel.publish(state="越界支撑" if supporting else ("ON" if enabled else "OFF"),
                                  mode=damping_mode, mm=position_mm, deg=angle_deg, speed=speed, spin=spin,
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
            try:
                impedance_log.writerow((stamp - started, int(enabled), position_mm, angle_deg,
                                        speed, spin, peak_torque, args.torque_limit, int(at_limit),
                                        *error, *task_torque, elevation, ref_elevation, *q, *(tau - task_torque),
                                        qd[1], brake_delta, int(supporting), damping_mode,
                                        *applied_d, int(release_mark), *tuning.stiffness, tuning.ratio,
                                        tuning.joint_k * applied_weight,
                                        tuning.joint_d * applied_weight, *tuning.gains,
                                        tau[2], measured, j3.feedback_age_s, j3.feedback_sequence,
                                        ",".join(position_check.rechecked), args.gravity_model))
            except OSError as error:
                raise HomeRequested(f"阻抗日志写入失败：{error}") from error
            if enabled:
                detail = (f"  阻尼 {damping_mode}  参考偏差 {position_mm:.1f} mm、{angle_deg:.2f}°"
                          f"  夹爪仰角 {elevation:+.1f}°（参考 {ref_elevation:+.1f}°）"
                          + ("  已达力矩限幅" if at_limit else ""))
            if brake_delta > .001:
                detail += f"  joint2 近下限减速（{np.degrees(q[1]):.1f}°）"
        if stamp - last_print >= .5:
            state = "越界支撑" if supporting else ("ON" if enabled else "OFF")
            print(f"{state}  末端 {speed:.3f} m/s、{spin:.3f} rad/s"
                  f"  关节峰值速度 {peak_joint_speed:.3f} rad/s"
                  f"  最大附加{label}力矩 {peak_torque:.3f} N·m{detail}", flush=True)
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
    print("准备回零，请托稳并带回允许范围。停稳后开始回零；再次 Ctrl+C 中止并失能。", flush=True)
    while True:
        excursion = np.max(np.maximum(lower - q, q - upper))
        if time.monotonic() - stamp > MAX_SAMPLE_SECONDS:
            raise RuntimeError("缓停反馈已过期")
        damping = np.clip(-BOUNDARY_DAMPING * velocity, -torque_limit, torque_limit)
        tau = checked_feedforward(model, data, pad_q_for_model(model, q), damping, gravity_fn=gravity_fn)
        for motor, torque, kd in zip(motors, tau, BASE_KD):
            motor.send_mit(0., 0., 0., kd, float(torque))
        if excursion <= HOME_ENTRY_MARGIN and np.max(np.abs(velocity)) <= .03:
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


def safe_home_after_drag(model, motors, joints, torque_limit=DEFAULT_IMPEDANCE_TORQUE_LIMIT, *,
                         gravity_fn=None, held=None):
    """Hold the measured pose, follow a minimum-jerk path to zero, then settle."""
    if held is None:
        q, started = settle_before_home(model, motors, joints, torque_limit, gravity_fn=gravity_fn)
    else:
        # Continue from the latched target at full gains. Do not release into free drag.
        time.sleep(SAMPLE_PERIOD)
        q, started = read_positions(motors, joints, enabled=True)
        if not 0 < started - held.stamp <= MAX_SAMPLE_SECONDS:
            raise RuntimeError("启动保护回零反馈间隔异常")
    print("正在回零，请让开路径。再次按 Ctrl+C 可中止并失能。", flush=True)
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

        if progress >= 1. and np.max(np.abs(q)) <= HOME_TOLERANCE:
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
    print("已回零，请托稳或放在支架上。保持 3 秒后用 2 秒逐步卸力。", flush=True)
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
        if error > HOME_TOLERANCE or speed > .03:
            if stamp >= unload_after:
                print("检测到零位移动，正在恢复支撑。请托稳机械臂。", flush=True)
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
    print("零位卸力完成，准备失能。", flush=True)


def run(args, cfg, model, frame_id, joints, output, *, gravity_fn=None):
    # Keep the live limit for boundary support and homing local to this session.
    args = copy(args)
    args.gravity_model = getattr(args, "gravity_model", "dynamics")
    phase = "连接及初始检查"
    log_file = None
    trace = None if args.preflight else StartupTrace()
    outcome = "正常结束"
    protection = None
    if not args.preflight:
        print("请保持工作区净空，并为失能后的机械臂提供支撑。Ctrl+C 结束测试。", flush=True)
        print("请托稳至“手动拖动已就绪”，等待 J3、J4 停稳。拖动越界时继续重力支撑，输入 q 后准备回零。终端输入断开也会尝试回零。"
                  "请全程留出回零路径，准备好零位支撑。", flush=True)
    try:
        with ExitStack() as cleanup:
            panel = None
            if getattr(args, "ui", False) and not args.preflight:
                initial = initial_tuning(args)
                panel = cleanup.enter_context(open_panel(initial, tuning_ceiling(initial, args.ui_torque_max),
                                                         args.damping_mode, args.joint_impedance))
            impedance_log = None
            if args.stiffness is not None and not args.preflight:
                log_file = cleanup.enter_context(output.open("x", newline="", encoding="utf-8"))
                impedance_log = csv.writer(log_file)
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
                                        "feedback_joint3_sequence", "position_recheck_joints", "gravity_model"))
                print(f"阻抗拖动日志：{output}", flush=True)
            bus = Controller(args.channel or cfg["channel"])
            cleanup.callback(bus.close)
            motors = [bus.add_robstride_motor(j.motor_id, j.feedback_id, j.model) for j in joints]
            if not hasattr(motors[0], "robstride_get_param_f32_host_id"):
                raise RuntimeError("本例需要 motorbridge 0.6.1 的 RS 指定 Host ID 读参接口")
            if not args.preflight and any(not callable(getattr(m, "get_state_snapshot", None)) for m in motors):
                raise RuntimeError("运动模式需要 motorbridge 0.6.1 的 get_state_snapshot，请运行 uv sync --locked")
            if args.preflight:
                initial, _ = read_positions(motors, joints)
                check_limits(model, initial, measured=True)
                samples = [initial]
                deadline = time.monotonic() + HOLD_SECONDS
                while time.monotonic() < deadline:
                    time.sleep(SAMPLE_PERIOD)
                    q, _ = read_positions(motors, joints)
                    check_limits(model, q, measured=True)
                    samples.append(q)
                drift = np.max(np.ptp(samples, axis=0))
                print(f"只读反馈，{len(samples)} 批，六轴角度 {np.degrees(samples[-1]).round(2)}°，"
                      f"最大峰峰值 {np.degrees(drift):.3f}°")
                gravity = checked_feedforward(model, model.createData(), pad_q_for_model(model, samples[-1]),
                                              np.zeros(len(joints)), gravity_fn=gravity_fn)
                print(f"当前模型重力前馈 {gravity.round(3)} N·m（只读预估）")
                return
            motor_map = {joint.name: motor for joint, motor in zip(joints, motors)}
            protection = TemperatureProtection(joints, motor_map, cfg["temperatures"])
            cleanup.callback(protection.close, disable_armed=True)
            protection.start()
            for motor in motors:
                with protection.command():
                    motor.ensure_mode(Mode.MIT, 1000)
            motors = [GuidanceMotor(j, m, protection) for j, m in zip(joints, motors)]
            phase = "使能及重力补偿建立"
            initial_sample = engage(motors, joints, model, impedance=args.stiffness is not None, panel=panel,
                                    gravity_fn=gravity_fn, trace=trace)
            if isinstance(initial_sample, HeldStart):
                phase = "启动暂停后回零"
                safe_home_after_drag(model, motors, joints, args.torque_limit, gravity_fn=gravity_fn,
                                     held=initial_sample)
                raise RuntimeError(f"{initial_sample.reason}，未进入拖动，已完成回零")
            phase = "手动拖动"
            home_phase = "回零"
            try:
                hand_guide(args, model, frame_id, motors, joints, initial_sample, impedance_log, panel,
                           gravity_fn=gravity_fn, trace=trace)
            except HomeRequested as error:
                home_phase = f"手动拖动（{error}）→ 回零"
                print(f"{error}。结束拖动。", flush=True)
            except KeyboardInterrupt:
                print("已停止手动拖动。", flush=True)
            if protection.reason:
                raise RuntimeError(protection.reason)
            phase = home_phase
            if panel:
                try:
                    panel.publish(phase="正在准备回零", phase_en="Preparing to return home")
                except OSError:
                    pass  # Closing the panel is itself a request to return home.
            safe_home_after_drag(model, motors, joints, args.torque_limit, gravity_fn=gravity_fn)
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
        if trace is not None:
            try:
                trace.save(output if args.stiffness is None else output.with_name("startup_" + output.name),
                           args.gravity_model)
            except OSError as error:
                print(f"写入启动记录失败：{error}", file=sys.stderr)
        if log_file is not None:
            try:
                with output.with_suffix(".exit.txt").open("x", encoding="utf-8") as status:
                    print(f"{phase}：{outcome}", file=status)
            except OSError as error:
                print(f"写入阻抗退出记录失败：{error}", file=sys.stderr)


def main(*, description=__doc__, default_impedance_limit=DEFAULT_IMPEDANCE_TORQUE_LIMIT, **defaults):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--impedance", action="store_true", help="手动拖动时增加末端位姿弹簧和阻尼")
    parser.add_argument("--ui", action=argparse.BooleanOptionalAction, default=True,
                        help="默认打开调参窗口，使用 --no-ui 仅在终端操作")
    parser.add_argument("--start-on", action="store_true", help="就绪后直接开启阻尼或阻抗，默认 OFF 重力补偿 + J3/J4 基础阻尼")
    if not defaults.get("impedance"):
        parser.add_argument("--startup-damping", action="store_true",
                            help="兼容旧命令，J3、J4 基础阻尼现已默认启用")
    parser.add_argument("--damping-mode", choices=("fixed", "mass"),
                        help="阻抗启动时选择固定阻尼或末端等效质量阻尼")
    parser.add_argument("--damping-ratio", type=float, help="等效质量模式的目标阻尼比")
    parser.add_argument("--joint-impedance", action=argparse.BooleanOptionalAction, default=False, help="开启末端阻抗并叠加 joint1 至 joint6 各自的弹簧和阻尼")
    gravity = parser.add_mutually_exclusive_group()
    gravity.add_argument("--urdf", type=Path, metavar="FILE",
                         help=f"指定 RS 扩展 URDF，默认先找 calibration/rs/default.urdf，未设置时用 {DEFAULT_RS_URDF.name}")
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
    parser.add_argument("--channel", help="覆盖 RS YAML 中的 CAN 接口")
    parser.add_argument("--gains", nargs=6, type=float, default=DEFAULT_GAINS,
                        metavar=("DX", "DY", "DZ", "DRX", "DRY", "DRZ"))
    parser.add_argument("--torque-limit", type=float, help=f"末端控制附加力矩限幅，阻抗默认 {default_impedance_limit:.2f} N·m，阻尼默认 0.25 N·m；在 UI 模式下指定可调最高值")
    parser.add_argument("--output", type=Path, help="CSV 文件路径，默认写入 logs/")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--preflight", action="store_true", help="连接 CAN，只读检查六轴位置和关节限位")
    checks.add_argument("--dry-run", action="store_true", help="检查配置和模型并打印试验参数")
    parser.set_defaults(**defaults)
    args = parser.parse_args()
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
    if args.ui:
        args.ui_torque_max = MAX_UI_TORQUE_LIMIT if args.torque_limit is None else args.torque_limit
        if not 0 < args.ui_torque_max <= MAX_UI_TORQUE_LIMIT:
            parser.error(f"--ui 的 --torque-limit 须大于 0 且不超过 {MAX_UI_TORQUE_LIMIT:.2f} N·m")
        args.torque_limit = min(default_limit, args.ui_torque_max)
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

    cfg = load_cfg("rebotarm_rs.yaml")
    model = load_robot_model(cfg["urdf_path"])
    gravity_fn = None
    try:
        if all(value is None for value in (args.urdf, args.params, args.gravity_npz,
                                           args.gravity_model, args.identified_dynamics)):
            # A broken link or unreadable local calibration must not select a different arm's fit.
            try:
                LOCAL_RS_URDF.lstat()
            except FileNotFoundError:
                args.urdf = DEFAULT_RS_URDF
            else:
                args.urdf = LOCAL_RS_URDF
        if args.urdf is not None:
            export = args.urdf.expanduser().resolve()
            model, gravity_fn, kind, digest = load_rs_urdf(model, export)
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
            zero_tau = checked_feedforward(model, model.createData(), np.zeros(6), np.zeros(6),
                                           gravity_fn=gravity_fn)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        parser.error(f"RS 辨识模型加载失败：{error}")
    print(f"RS 动力学模型 · {export}")
    if gravity_fn is None:
        print("重力前馈 · dynamics · 动力学模型重力项")
    elif args.urdf is not None:
        print(f"重力前馈 · {args.gravity_model} · 使用扩展 URDF 内嵌重力及偏置配置 · 摩擦前馈关闭")
    elif args.params is not None:
        print(f"重力前馈 · {args.gravity_model} · Hopcan 内嵌静态重力 · 动态惯量用于等效质量阻尼 · 摩擦前馈关闭")
    elif args.gravity_npz is not None:
        print(f"重力前馈 · {args.gravity_model} · RS 自定义静态参数 · {args.gravity_npz}")
    else:
        label = {"static": "112 姿态带偏置", "static-121": "121 姿态带偏置",
                 "static-no-offset": "112 姿态无偏置"}[args.gravity_model]
        print(f"重力前馈 · {args.gravity_model} · RS 空夹爪 {label} · {STATIC_RS_FITS[args.gravity_model][0]}")
    if args.dry_run:
        print(f"零位重力前馈 {zero_tau.round(3)} N·m（离线预估）")
    frame_id = model.getFrameId(cfg["end_effector_frame"])
    joint_names = cfg["groups"]["arm"]["joints"]
    joints_by_name = {joint.name: joint for joint in cfg["joints"]}
    joints = [joints_by_name[name] for name in joint_names]
    if (get_arm_joint_count(model, frame_id) != 6 or len(joints) != 6
            or joint_names != list(model.names)[1:7] or joint_names[0] != "joint1"
            or any(joint.vendor != "robstride" for joint in joints)):
        parser.error("RS 配置中的 arm 组必须与 URDF 的六个机械臂关节一致")
    print(f"RS · {args.channel or cfg['channel']} · 手动拖动"
          f" · 阻尼 {list(args.gains)} · 限幅 {args.torque_limit:g} N·m")
    if not args.preflight:
        control = "阻抗" if args.impedance else "阻尼"
        print(f"就绪后{control} {'ON' if args.start_on else 'OFF · 重力补偿 + J3/J4 基础阻尼'}")
        print(f"拖动基础阻尼 · J3 Kd {BASE_KD[2]:g} · J4 Kd {BASE_KD[3]:g} · ON/OFF 均保留")
    if args.impedance:
        print(f"笛卡尔阻抗 · 平移刚度 {list(args.stiffness[:3])} N/m"
              f" · 旋转刚度 {list(args.stiffness[3:])} N·m/rad")
    if args.ui and not args.preflight:
        print(f"UI 附加力矩限幅 · 启动 {args.torque_limit:.2f} N·m · 可调最高 {args.ui_torque_max:.2f} N·m")
    if args.joint_impedance:
        print(f"joint1 至 joint6 叠加关节阻抗 · 每轴刚度 {JOINT_STIFFNESS:g} N·m/rad"
              f" · 每轴阻尼 {JOINT_DAMPING:g} N·m·s/rad")
    if args.dry_run:
        return 0

    mode = "impedance" if args.impedance else "damping_startup"
    if args.joint_impedance:
        mode = "impedance_joint"
    mode += "_identified" if gravity_fn is None else f"_{args.gravity_model}"
    output = args.output or Path("logs") / f"rs_cartesian_{mode}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    if not args.preflight and not sys.stdin.isatty():
        parser.error("请从现场交互终端启动手动拖动，以便输入 q 或按 Ctrl+C 退出")
    if not args.preflight:
        if output.exists():
            parser.error(f"CSV 已存在：{output}")
        if args.impedance:
            output.parent.mkdir(parents=True, exist_ok=True)
    try:
        run(args, cfg, model, frame_id, joints, output, gravity_fn=gravity_fn)
    except KeyboardInterrupt:
        print("测试已中断。", file=sys.stderr)
        return 130
    except (CallError, RuntimeError, OSError) as error:
        print(f"测试结束：{error}", file=sys.stderr)
        return 1
    return 0
