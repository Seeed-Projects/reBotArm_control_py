"""Stationary six-axis telemetry, optionally followed by a supported gravity ramp."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
import csv
from datetime import datetime
import math
from pathlib import Path
import sys
import time

import numpy as np
from motorbridge import CallError, Controller, Mode

from reBotArm_control_py.actuator import load_cfg
from reBotArm_control_py.actuator.temperature import TemperatureProtection
from reBotArm_control_py.dynamics.identified_rs import load_identified_rs_model
from reBotArm_control_py.dynamics.static_rs import STATIC_RS_FITS, load_rs_static_gravity
from reBotArm_control_py.kinematics import load_robot_model, pad_q_for_model
from example.rs_hand_guidance import checked_feedforward

PERIOD = .020
MAX_GAP = .100
RAMP_SECONDS = 1.
BASELINE_SECONDS = 2.
STILL_WINDOW_S = .25
STILL_SPAN_RAD = np.deg2rad(.1)
RS_MECH_POS = 0x7019
RS_IQ_FILTERED = 0x701A
RS_POSITION_TOL = np.deg2rad(2.)


def read_batch(joints, motors, enabled, temperature_limit, *, confirming_enable=False,
               recheck_position=False):
    """Require a new status after the batch starts. Never substitute cached zeros."""
    start = time.monotonic()
    deadline = start + MAX_GAP
    rs = joints[0].vendor == "robstride"
    previous = [motor.get_state_snapshot() for motor in motors]
    if not rs:
        for motor in motors:
            motor.request_feedback()

    def read_one(joint, motor, before, since):
        position = iq = iq_time = None
        if rs:
            for register in (RS_MECH_POS, RS_IQ_FILTERED):
                remaining_ms = int((deadline - time.monotonic()) * 1000)
                if remaining_ms < 1:
                    raise RuntimeError(f"{joint.name} 六轴采样超时")
                try:
                    value = motor.robstride_get_param_f32_host_id(
                        register, joint.feedback_id, min(30, remaining_ms))
                except CallError as exc:
                    raise RuntimeError(f"{joint.name} 读取 {register:#x} 失败 · {exc}") from exc
                if not np.isfinite(value):
                    raise RuntimeError(f"{joint.name} 参数 {register:#x} 无效")
                if register == RS_MECH_POS:
                    position = value
                    position_time = time.monotonic()
                else:
                    iq = value
                    iq_time = time.monotonic()

        while True:
            sample = motor.get_state_snapshot()
            now = time.monotonic()
            if now >= deadline:
                raise RuntimeError(f"{joint.name} 未在 100 ms 内取得新反馈")
            if sample is not None and (before is None or sample.feedback_sequence > before.feedback_sequence):
                if 0 <= sample.feedback_age_s <= MAX_GAP and now - sample.feedback_age_s >= since:
                    # A DM status request from before enable can still be in flight.
                    # Only allow this transition while waiting for the first ACK.
                    if (not rs and confirming_enable and sample.state.status_code == 0
                            and not sample.state.fault_code and sample.state.can_id == joint.motor_id
                            and sample.state.arbitration_id == joint.feedback_id):
                        before = sample
                        time.sleep(.001)
                        motor.request_feedback()
                        continue
                    break
            time.sleep(.0005)

        state = sample.state
        fault = getattr(state, "fault_code", 0)
        if rs:
            fault |= (state.arbitration_id >> 16) & 0x3f
            fault |= motor.robstride_get_fault_report()[0]
            motor_id = (state.arbitration_id >> 8) & 0xff
            host_id = state.arbitration_id & 0xff
        else:
            motor_id, host_id = state.can_id, state.arbitration_id
            position = state.pos
            position_time = now - sample.feedback_age_s
        if (motor_id, host_id) != (joint.motor_id, joint.feedback_id):
            raise RuntimeError(f"{joint.name} 反馈 ID ({motor_id:#x}, {host_id:#x}) 与配置不符"
                               f"（预期 {joint.motor_id:#x}, {joint.feedback_id:#x}）")
        expected = (2 if rs else 1) if enabled else 0
        if fault or state.status_code != expected:
            raise RuntimeError(f"{joint.name} 状态 {state.status_code}（预期 {expected}），故障 {fault:#x}")
        temperatures = [state.t_mos] if rs else [state.t_mos, state.t_rotor]
        if not np.all(np.isfinite([state.pos, state.vel, state.torq, *temperatures])):
            raise RuntimeError(f"{joint.name} 反馈含无效值")
        if max(temperatures) >= temperature_limit:
            raise RuntimeError(f"{joint.name} 温度达到 {max(temperatures):.1f} °C")
        row = dict(joint=joint.name, model=joint.model, sequence=sample.feedback_sequence,
                   received_s=now - sample.feedback_age_s, state=state.status_code,
                   position_rad=position, position_s=position_time, status_rad=state.pos,
                   reported_velocity_rad_s=state.vel, velocity_fd_rad_s=None,
                   feedback_nm=state.torq, mos_c=state.t_mos, rotor_c=None if rs else state.t_rotor,
                   iq_filtered_a=iq, iq_read_s=iq_time)
        return row, sample

    rows = []
    for joint, motor, before in zip(joints, motors, previous):
        row, sample = read_one(joint, motor, before, start)
        position, status = row["position_rad"], row["status_rad"]
        if rs and abs(position - status) > RS_POSITION_TOL:
            message = f"{joint.name} mechPos {position:g} 与状态角 {status:g} rad 不一致"
            # Only retry an impossible register reading, never an ordinary
            # disagreement, a motor fault, a timeout or a stale status.
            if not recheck_position or abs(position) <= 2 * np.pi or abs(status) > np.pi:
                raise RuntimeError(message)
            recheck_position = False
            try:
                row, _ = read_one(joint, motor, sample, time.monotonic())
            except RuntimeError as error:
                raise RuntimeError(f"{message}，复读失败 · {error}") from error
            if (abs(row["position_rad"] - row["status_rad"]) > RS_POSITION_TOL
                    or abs(row["position_rad"] - status) > RS_POSITION_TOL):
                raise RuntimeError(f"{message}，复读仍不一致 · mechPos {row['position_rad']:g}，"
                                   f"状态角 {row['status_rad']:g} rad")
            row["rejected_mech_pos_rad"] = position
        rows.append(row)
    return rows


def check_pose(q, model):
    # Small zero offsets are allowed for feedback only, never position targets.
    margin = np.deg2rad([0., .5, .5, 0., 0., 0.])
    outside = (q < model.lowerPositionLimit[:6] - margin) | (q > model.upperPositionLimit[:6] + margin)
    if outside.any():
        i = np.flatnonzero(outside)[0]
        raise RuntimeError(f"joint{i+1} 位置越界 {np.degrees(q[i]):.3f}°")


def check_displacement(q, reference, tolerance, label):
    delta = np.degrees(q - reference)
    i = np.argmax(abs(delta))
    if abs(delta[i]) > tolerance:
        raise RuntimeError(f"{label} joint{i+1} 移动 {delta[i]:+.3f}°，超过 {tolerance:g}°")


class GravityMotion:
    """Separate startup travel from movement after the arm has settled."""

    def __init__(self, initial):
        self.window = deque([(0., initial)])
        self.anchor = None

    def update(self, elapsed, q):
        cutoff = elapsed - STILL_WINDOW_S
        while len(self.window) > 1 and self.window[1][0] <= cutoff:
            self.window.popleft()
        # During startup only check rapid travel, not cumulative displacement
        # from the supported, unpowered pose.
        if self.anchor is None:
            check_displacement(q, self.window[0][1], 3., "短时快速移动")
        else:
            check_displacement(q, self.anchor, 3., "相对启动后姿态")
        self.window.append((elapsed, q))
        still = (self.window[0][0] >= RAMP_SECONDS
                 and np.all(np.ptp([p for _, p in self.window], axis=0) <= STILL_SPAN_RAD))
        # Do not track a continually drifting arm for the entire acquisition.
        if self.anchor is None and (still or elapsed >= 2 * RAMP_SECONDS):
            self.anchor = q.copy()
        return still


def record_phase(joints, motors, model, cfg, records, duration, *, protection=None, reference=None,
                 disabled_phase="baseline", program=None):
    active = protection is not None
    data = model.createData()
    start = time.monotonic()
    tick = start
    previous = None
    previous_rows = None
    # One recheck for the entire automatic run, within the original batch deadline.
    recheck_position = program is not None and joints[0].vendor == "robstride"
    motion = GravityMotion(reference) if active and program is None else None
    total = duration + 2 * RAMP_SECONDS if active else duration
    while True:
        delay = tick - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        began = time.monotonic()
        rows = read_batch(joints, motors, active, cfg["temperatures"].return_zero_c,
                          confirming_enable=active and previous is None,
                          recheck_position=recheck_position)
        if recheck_position and any("rejected_mech_pos_rad" in row for row in rows):
            recheck_position = False
        stamp = time.monotonic()
        elapsed = stamp - start
        q = np.array([r["position_rad"] for r in rows])
        check_pose(q, model)
        if reference is None:
            reference = q.copy()
        phase = disabled_phase
        commands = None
        target = None
        done = elapsed >= total
        if program is not None:
            target = program.step(elapsed, q)
            phase, fraction, done = target.phase, target.gain, target.done
        elif active:
            still = motion.update(elapsed, q)
            if elapsed < RAMP_SECONDS:
                phase = "ramp_up"
            elif elapsed < RAMP_SECONDS + duration:
                phase = "gravity" if still else "settling"
            else:
                phase = "ramp_down"
            fraction = max(0., min(1., elapsed / RAMP_SECONDS, (total - elapsed) / RAMP_SECONDS))
        else:
            check_displacement(q, reference, .5, "失能基线期间")
        if active:
            gravity = gravity_command(cfg, model, data, q)
            commands = fraction * gravity
            if target is not None:
                program.check_effort(target, q, commands, rows)

        cycle = stamp - previous if previous is not None else stamp - start
        if cycle <= 0 or cycle > MAX_GAP:
            raise RuntimeError(f"采样间隔异常 {cycle*1000:.1f} ms")
        for i, row in enumerate(rows):
            row.update(phase=phase, gravity_model=cfg["gravity_model"], gravity_file=cfg["gravity_file"],
                       cycle_s=cycle if previous is not None else None,
                       sample_s=stamp, read_s=stamp - began, age_s=stamp - row["received_s"],
                       sent_s=None, command_nm=None, previous_command_nm=None, residual_nm=None)
            if previous_rows is not None:
                prior = previous_rows[i]
                dt = row["position_s"] - prior["position_s"]
                if dt > 0:
                    row["velocity_fd_rad_s"] = (row["position_rad"] - prior["position_rad"]) / dt
                if active and row["received_s"] > prior["sent_s"]:
                    row["previous_command_nm"] = prior["command_nm"]
                    row["residual_nm"] = row["feedback_nm"] - prior["command_nm"]
        if active:
            oldest = min(min(r["received_s"], r["position_s"]) for r in rows)
            with protection.command():
                for i, (motor, torque, row) in enumerate(zip(motors, commands, rows)):
                    if time.monotonic() - oldest > MAX_GAP:
                        raise RuntimeError("发送前采样已过期")
                    pos = kp = kd = 0.
                    if target is not None:
                        pos = float(target.position[i])
                        kp, kd = fraction * joints[i].kp, fraction * joints[i].kd
                        row.update(pose=target.pose, target_rad=pos, kp=kp, kd=kd)
                    motor.send_mit(pos, 0., kp, kd, float(torque))
                    row["sent_s"] = time.monotonic()
                    row["command_nm"] = torque
        previous_rows = rows
        records.extend(rows)
        previous = stamp
        if done:
            return q
        # Skip missed deadlines instead of sending a burst to catch up.
        tick += PERIOD
        late = time.monotonic() - tick
        if late > 0:
            tick += math.ceil(late / PERIOD) * PERIOD


def acquire(cfg, joints, model, channel, args, records, *, verify_disabled=False, program=None):
    rs = joints[0].vendor == "robstride"
    with ExitStack() as stack:
        bus = (Controller.from_dm_serial(channel, 921600)
               if not rs and channel.startswith("/dev/") else Controller(channel))
        stack.callback(bus.close)
        add = bus.add_robstride_motor if rs else bus.add_damiao_motor
        motors = [add(j.motor_id, j.feedback_id, j.model) for j in joints]
        if not all(callable(getattr(m, "get_state_snapshot", None)) for m in motors):
            raise RuntimeError("需要支持 get_state_snapshot 的 motorbridge 0.6.1")
        with ExitStack() as baseline:
            if rs:
                for motor in motors:
                    baseline.callback(motor.robstride_set_active_report, False)
                    motor.robstride_set_active_report(True)
            print("记录失能基线，请保持六轴静止。", flush=True)
            reference = record_phase(joints, motors, model, cfg, records,
                                     BASELINE_SECONDS if args.gravity else args.duration)
        if not args.gravity:
            return
        if program is not None:
            program.prepare(reference)

        def verify_after_close(exc_type, exc, tb):
            # Registered before the motor guard so cleanup disables first. Preserve
            # any primary fault even if a broken bus also prevents verification.
            if exc is not None and program is None:
                return
            try:
                with ExitStack() as reporting:
                    if rs:
                        for motor in motors:
                            reporting.callback(motor.robstride_set_active_report, False)
                            motor.robstride_set_active_report(True)
                    record_phase(joints, motors, model, cfg, records, 0., disabled_phase="postcheck")
            except (RuntimeError, CallError, OSError) as error:
                message = f"失能复查未通过，请保持支撑 · {error}"
                if exc is None:
                    raise RuntimeError(message) from error
                print(message, file=sys.stderr, flush=True)
            else:
                print("已从新反馈确认六轴失能。", flush=True)

        if verify_disabled:
            stack.push(verify_after_close)
        with ExitStack() as active:
            protection = TemperatureProtection(joints, dict(zip(cfg["groups"]["arm"]["joints"], motors)),
                                               cfg["temperatures"], stationary=True)
            active.callback(protection.close, disable_armed=True)
            protection.start()
            if program is not None:
                # The operator may have spent time looking at the path preview.
                # Recheck status and pose before touching the control modes.
                fresh = read_batch(joints, motors, False, cfg["temperatures"].return_zero_c)
                measured = np.array([row["position_rad"] for row in fresh])
                check_pose(measured, model)
                check_displacement(measured, reference, .5, "路径确认期间")
            for motor in motors:
                with protection.command():
                    motor.ensure_mode(Mode.MIT, 1000)
            latest = read_batch(joints, motors, False, cfg["temperatures"].return_zero_c)
            q = np.array([row["position_rad"] for row in latest])
            check_pose(q, model)
            check_displacement(q, reference, .5, "使能前")
            gravity_command(cfg, model, model.createData(), q)
            if program is None:
                print("正在使能并渐入重力补偿。全程保持支撑，结束时原位卸力。", flush=True)
            else:
                print("正在使能。请远离运动范围并准备急停。", flush=True)
            for joint, motor in zip(joints, motors):
                with protection.command():
                    protection.before_enable([joint.name])
                    motor.enable()
                    motor.send_mit(0., 0., 0., 0., 0.)
            record_phase(joints, motors, model, cfg, records, args.duration,
                         protection=protection, reference=q, program=program)
        if protection.reason:
            raise RuntimeError(protection.reason)


def write_samples(records, stream, *, names=None):
    if not records:
        return
    origin = min(min(r["received_s"], r["position_s"]) for r in records[:6])
    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
    if names:
        writer.writerow({key: names.get(key, key) for key in writer.fieldnames})
    else:
        writer.writeheader()
    for record in records:
        row = record.copy()
        for field in ("received_s", "position_s", "sample_s", "sent_s", "iq_read_s"):
            if row[field] is not None:
                row[field] -= origin
        writer.writerow(row)


def report(records, stream):
    write_samples(records, stream)
    settling = sum(r["phase"] == "settling" for r in records[::6])
    if settling:
        print(f"满额补偿时有 {settling} 批尚未稳定，已保存，未计入静态统计。")
        if not any(r["phase"] == "gravity" for r in records):
            print("未采到稳定的重力补偿数据。")
    for phase in ("baseline", "gravity"):
        selected = [row for row in records if row["phase"] == phase]
        if not selected:
            continue
        dt = [r["cycle_s"] for r in selected[::6] if r["cycle_s"] is not None]
        print(f"{phase} · {len(selected)//6} 批")
        if dt:
            print(f"实测 {1/np.mean(dt):.1f} Hz · 周期 P50/P95/最大值 {np.round(np.percentile(dt,[50,95,100])*1000,2)} ms")
        for i in range(6):
            group = selected[i::6]
            tau = [r["feedback_nm"] for r in group]
            # Gravity rows follow a complete window at full compensation.
            delta = [r["residual_nm"] for r in group if r["residual_nm"] is not None]
            info = f"反馈中位数 {np.median(tau):+.4f} · 标准差 {np.std(tau):.4f} N·m"
            if delta:
                info += f" · 反馈减上一指令中位数 {np.median(delta):+.4f} N·m"
            print(f"  {group[0]['joint']}  {info}")


def add_gravity_option(parser, hardware):
    if hardware == "rs":
        parser.add_argument("--gravity-model", choices=(*STATIC_RS_FITS, "dynamics"), default="static",
                            help="默认采用 RS 空夹爪 112 姿态带偏置参数，可对比无偏置版或原动力学模型")
    else:
        parser.set_defaults(gravity_model="dm_urdf")


def gravity_command(cfg, model, data, q):
    """Use the same checked gravity term for planning, enabling and every active cycle."""
    return checked_feedforward(model, data, pad_q_for_model(model, q), np.zeros(6),
                               gravity_fn=cfg["gravity_fn"])


def load_setup(hardware, gravity_model):
    cfg = load_cfg(f"rebotarm_{hardware}.yaml").copy()
    by_name = {joint.name: joint for joint in cfg["joints"]}
    joints = [by_name[name] for name in cfg["groups"]["arm"]["joints"]]
    model = load_robot_model(cfg["urdf_path"])
    vendor = "robstride" if hardware == "rs" else "damiao"
    if (len(joints) != 6 or [j.name for j in joints] != list(model.names)[1:7]
            or len({j.motor_id for j in joints}) != 6 or any(j.vendor != vendor for j in joints)):
        raise ValueError("硬件配置与六轴关节链不匹配")
    cfg.update(gravity_model=gravity_model, gravity_fn=None, gravity_file=Path(cfg["urdf_path"]).name)
    if hardware == "rs":
        model = load_identified_rs_model(model)
        if gravity_model == "dynamics":
            cfg["gravity_file"] = "joint_dynamics.yaml"
        else:
            cfg["gravity_fn"] = load_rs_static_gravity(model, gravity_model)
            cfg["gravity_file"] = STATIC_RS_FITS[gravity_model][0]
    elif gravity_model != "dm_urdf":
        raise ValueError("DM 仅支持自身的 URDF 重力模型")
    print(f"重力模型 · {gravity_model} · {cfg['gravity_file']}")
    return cfg, joints, model


def main(hardware):
    parser = argparse.ArgumentParser(description=f"{hardware.upper()} 六轴静态力矩与采样周期诊断，默认失能采集")
    add_gravity_option(parser, hardware)
    parser.add_argument("--gravity", action="store_true", help="基线后使能六轴，渐入重力补偿，原位卸力并失能")
    parser.add_argument("--duration", type=float, default=5., help="满额补偿或单独失能采集秒数，1 至 60")
    parser.add_argument("--channel", help="覆盖 CAN 接口或 DM 串口")
    parser.add_argument("--output", type=Path, help="指定新 CSV 路径")
    parser.add_argument("--dry-run", action="store_true", help="离线检查配置")
    args = parser.parse_args()
    if not 1 <= args.duration <= 60:
        parser.error("--duration 需在 1 至 60 秒之间")
    try:
        cfg, joints, model = load_setup(hardware, args.gravity_model)
        if args.dry_run:
            tau = gravity_command(cfg, model, model.createData(), np.zeros(6))
            print(f"零位重力前馈 {tau.round(3)} N·m（离线预估）")
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))
    channel = args.channel or cfg["channel"]
    mode = "gravity" if args.gravity else "baseline"
    label = "满额补偿" if args.gravity else "失能采集"
    print(f"{hardware.upper()} · {channel} · {mode} · {label} {args.duration:g} s · 目标 {1/PERIOD:g} Hz")
    print("RS 记录滤波 Iq，MIT 电流目标不可见。" if hardware == "rs" else "DM 状态帧无 Iq，电流列留空。")
    if args.dry_run:
        return 0
    if args.gravity:
        if not sys.stdin.isatty():
            parser.error("使能测试需要现场交互终端")
        print("请先固定支撑空载手臂，保持静止。异常或 Ctrl+C 会中断并请求失能。", flush=True)
    output = args.output or Path("logs") / f"{hardware}_torque_{mode}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    records = []
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", newline="", encoding="utf-8") as stream:
            print(f"诊断日志 · {output}", flush=True)
            try:
                acquire(cfg, joints, model, channel, args, records)
            finally:
                report(records, stream)
    except KeyboardInterrupt:
        print("诊断已中断", file=sys.stderr)
        return 130
    except (CallError, RuntimeError, OSError) as error:
        print(f"诊断失败 · {error}", file=sys.stderr)
        return 1
    return 0
