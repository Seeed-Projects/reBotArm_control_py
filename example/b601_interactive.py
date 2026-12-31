"""Local RS parameters for 7–12 and drawing examples 14/15, plus the 7/8 console."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import yaml

from example import b601_exit
from reBotArm_control_py.actuator import RebotArm, load_cfg
from reBotArm_control_py.calibration.profile import MITProfile
from reBotArm_control_py.controllers import RebotArmEndPose
from reBotArm_control_py.controllers.measured_motion import MeasuredMotion
from reBotArm_control_py.dynamics.identified_rs import DEFAULT_RS_IDENTIFICATION
from reBotArm_control_py.dynamics.rs_urdf import LOCAL_RS_URDF
from reBotArm_control_py.kinematics import joint_to_pose


RS_DEFAULT = Path(__file__).resolve().parents[1] / "calibration/rs/interactive.yaml"
RS_BUNDLED = DEFAULT_RS_IDENTIFICATION.with_name("ReBot_Arm_RS_121.urdf")


def local_pair(cfg=None):
    """Only these examples opt into the pair selected on the local RS arm."""
    if cfg is None:
        cfg = load_cfg()
    if cfg["arm_control_mode"] != "mit" or cfg["end_effector_frame"] != "gripper_end":
        return None, None
    try:
        RS_DEFAULT.lstat()
    except FileNotFoundError:
        return None, None
    try:
        doc = yaml.safe_load(RS_DEFAULT.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"无法解析 {RS_DEFAULT}，{exc}") from exc
    keys = ("identified_urdf", "mit_profile")
    if not isinstance(doc, dict) or not all(isinstance(doc.get(k), str) and doc[k].strip() for k in keys):
        raise ValueError(f"{RS_DEFAULT} 需要同时指定 identified_urdf 和 mit_profile")
    return tuple(RS_DEFAULT.parent / doc[k] for k in keys)


def guidance_pair(cfg, *, local=LOCAL_RS_URDF, bundled=RS_BUNDLED):
    """RS guidance can also use the previously installed URDF or the bundled fit."""
    model, profile = local_pair(cfg)
    if profile is not None:
        return model, profile
    try:
        local.lstat()
    except FileNotFoundError:
        return bundled, None
    return local, None


def profile_rate(mit_profile):
    """Read the selected pair's rate before constructing the arm or the controller."""
    profile, _ = MITProfile._decode(mit_profile)
    return profile.rate_hz


def tuned_controller(cls, identified_urdf, mit_profile):
    robot = RebotArm(rate=profile_rate(mit_profile))
    ctrl = cls(robot, identified_urdf=identified_urdf, mit_profile=mit_profile)
    print(f"控制频率 {robot.rate} Hz  模型 {identified_urdf}  MIT 参数 {mit_profile}", flush=True)
    return ctrl


def make_controller(identified_urdf=None, mit_profile=None):
    # An explicit URDF must never be paired with an unrelated local profile.
    if identified_urdf is None and mit_profile is None:
        identified_urdf, mit_profile = local_pair()
    if mit_profile is not None:
        return tuned_controller(MeasuredMotion, identified_urdf, mit_profile)
    robot = RebotArm()
    ctrl = RebotArmEndPose(robot, identified_urdf=identified_urdf)
    print(f"控制频率 {robot.rate} Hz  模型 {identified_urdf or '默认'}  MIT 参数 硬件配置", flush=True)
    return ctrl


def save_failure(ctrl, reason, *, example, target=None, measured=None):
    """Best-effort diagnostics in the console thread, outside the servo."""
    now = datetime.now()
    label = "ik7" if example == 7 else "traj8"
    path = Path("logs/b601_shapes") / f"{now:%Y%m%d-%H%M%S-%f}-{label}.failure.json"
    info = dict(time=now.isoformat(), reason=str(reason), rate_hz=ctrl.rebotarm.rate,
                urdf_sha256=ctrl.dynamics.urdf_sha256, mit_profile_sha256=ctrl.mit_profile_sha256,
                target=target, measured_rad=None if measured is None else measured.tolist())
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        print(f"  案例 {example} 诊断记录 {path}", flush=True)
    except (OSError, TypeError, ValueError) as exc:
        print(f"  诊断记录未写入，{exc}", file=sys.stderr)


def parse_target(values, q, example):
    vals = [float(v) for v in values]
    if example == 7 and (len(vals) not in (3, 6) or not np.all(np.isfinite(vals))):
        raise ValueError("输入 x y z [roll pitch yaw]，单位为米、弧度")
    if example == 8 and (len(vals) not in (3, 6, 7) or not np.all(np.isfinite(vals))):
        raise ValueError("输入 x y z [roll pitch yaw [duration]]，单位为米、弧度、秒")
    if len(vals) == 3:
        _, rpy = joint_to_pose(q)
        vals.extend(rpy)
    if example == 8 and len(vals) == 6:
        vals.append(2.)
    return dict(zip(("x", "y", "z", "roll", "pitch", "yaw", "duration"), vals))


def submit(ctrl, example, target):
    if example == 7:
        return ctrl.move_to_ik(**target)
    return ctrl.move_to_traj(**target)


def run_interactive(ctrl, example):
    robot = ctrl.rebotarm
    command = previous_error = error = None
    measured = False
    try:
        try:
            ctrl.start()
            measured = isinstance(ctrl, MeasuredMotion) and ctrl.operator_return
            try:
                command = interactive(ctrl, example)
            except KeyboardInterrupt:
                # Also cancel an in-progress plan, not only the input prompt.
                command = "Ctrl+C"
            previous_error = ctrl.last_error
            if measured:
                b601_exit.park_after_command(ctrl)
        finally:
            if measured or command is None or robot.control_loop_error or robot.temperature_stop_reason:
                b601_exit.disconnect(ctrl)
            else:
                # Untuned controller: explicitly request its own checked home
                # even if a Cartesian request was rejected earlier.
                ctrl.end(home=True)
        error = robot.temperature_stop_reason or robot.control_loop_error or ctrl.last_error
        if error or (measured and not ctrl.home_confirmed):
            raise RuntimeError(f"退出时未确认回零，{error or ctrl.home_issue}")
    except BaseException as exc:
        error = str(exc) or type(exc).__name__
        raise
    finally:
        if measured:
            b601_exit.record_return(ctrl, example, command, error, previous_error=previous_error,
                                    urdf_sha256=ctrl.dynamics.urdf_sha256, mit_profile_sha256=ctrl.mit_profile_sha256)


def main(example, argv=()) -> int:
    name = "点到点 IK" if example == 7 else "笛卡尔轨迹"
    parser = argparse.ArgumentParser(description=f"案例 {example} · {name}。默认使能真机。", allow_abbrev=False)
    parser.add_argument("--check-only", type=float, nargs="+", metavar="VALUE",
                        help="仅离线检查一条目标，例如 --check-only 0.3 0 0.4")
    parser.add_argument("--start-deg", type=float, nargs=6, help="离线检查起始关节角，默认零位")
    parser.add_argument("--identified-urdf", type=Path, help="本机辨识 URDF")
    parser.add_argument("--mit-profile", type=Path, help="案例 14 的配套 YAML，沿用其控制频率")
    args = parser.parse_args(argv)
    if args.start_deg is not None and args.check_only is None:
        parser.error("--start-deg 仅用于 --check-only")
    if args.mit_profile and not args.identified_urdf:
        parser.error("--mit-profile 需要对应的 --identified-urdf")
    ctrl = make_controller(args.identified_urdf, args.mit_profile)
    if args.check_only is not None:
        from example.b601_drawing import _PlanningOnly
        measured = np.deg2rad(args.start_deg or [0.]*6)
        ctrl._prepare_geometry()
        initial = ctrl._initial_reference(ctrl._checked_measurement(measured))
        preview = _PlanningOnly(ctrl._planner, initial, ctrl._posvel_lead_s)
        submit(preview, example, parse_target(args.check_only, measured, example))
        print(f"离线规划通过，时长 {preview.path.duration:.3f} s，未连接设备。")
        return 0

    run_interactive(ctrl, example)
    print("\n完成 / Done.")
    return 0


def interactive(ctrl, example):
    rebotarm = ctrl.rebotarm
    print("--- 已启动末端位置控制器 ---\n")
    print("--- End-effector pose controller started ---\n")
    print("q 或 Ctrl+C 尝试关节回零。请提前清空回程，备好零位承托。", flush=True)

    while True:
        try:
            line = input("> ").split("#", 1)[0].strip()
        except EOFError:
            return "EOF"

        if not line:
            continue
        if line.lower() in ("q", "quit", "exit"):
            return line.lower()

        # The servo owns CAN reads. Never request a second set of frames or
        # replace missing arm measurements with zeros in the input thread.
        try:
            q, gripper = ctrl.measured_positions()
        except RuntimeError as exc:
            save_failure(ctrl, exc, example=example)
            raise
        if line.lower() == "state":
            print(f"  机械臂 / Arm (rad): {[f'{v:+.5f}' for v in q]}")
            if gripper is not None:
                print(f"  夹爪 / Gripper (rad): {gripper:+.3f}")
            continue

        if line.lower() == "end_state":
            pos, rpy = joint_to_pose(q)
            px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
            rx, ry, rz = float(rpy[0]), float(rpy[1]), float(rpy[2])
            print(f"  pos=[{px:+.3f} {py:+.3f} {pz:+.3f}] m  rpy=[{rx:+.2f} {ry:+.2f} {rz:+.2f}] rad")
            continue

        parts = line.split()
        cmd = parts[0].lower()

        if cmd == "g" and len(parts) >= 2:
            try:
                pos = float(parts[1])
                ctrl.set_gripper_target(pos)
                print(f"  夹爪 / Gripper -> {pos:.3f} rad")
            except ValueError:
                print("  用法 / Usage: g <pos>")
            continue

        try:
            target = parse_target(parts, q, example)
        except ValueError as exc:
            print(f"  输入有误，{exc}")
            continue
        if submit(ctrl, example, target):
            duration = f"请求时长 {target['duration']:g} s，" if example == 8 else ""
            print(f"  轨迹已接受，{duration}尚未确认到位。")
        else:
            reason = rebotarm.temperature_stop_reason or rebotarm.control_loop_error or ctrl.last_error
            print(f"  轨迹未接受，{reason or '未提供原因'}。提交时关节角 (°) {np.rad2deg(q).round(5).tolist()}",
                  flush=True)
            save_failure(ctrl, reason, example=example, target=target, measured=q)
            if not rebotarm.control_loop_active or rebotarm.temperature_stop_reason or rebotarm.control_loop_error:
                raise RuntimeError(str(reason or "控制循环已停止"))
            print("  上一指令可能仍在执行或保持。控制正常时，输入 q 或按 Ctrl+C 尝试关节回零。")


def run_cli(example):
    try:
        return main(example, sys.argv[1:])
    except KeyboardInterrupt:
        print("已中断，未确认回零。", file=sys.stderr)
        return 130
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"未完成，{exc}", file=sys.stderr)
        return 1
