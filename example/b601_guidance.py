"""Parameter selection and operator exit shared by RS gravity examples 9 and 10."""
import argparse
from datetime import datetime
import json
import select
import sys

import numpy as np

from example import b601_exit, b601_interactive
from reBotArm_control_py.actuator import RebotArm, load_cfg
from reBotArm_control_py.controllers.guided_home import GUIDED_RATE_HZ
from reBotArm_control_py.controllers.hand_guiding import GuideSupport, PolicyIKHandGuiding


def make_guided(cls):
    cfg = load_cfg()
    if cfg["arm_control_mode"] != "mit" or cfg["end_effector_frame"] != "gripper_end":
        return None
    urdf, profile = b601_interactive.guidance_pair(cfg)
    if profile is None:
        ctrl = cls(RebotArm(rate=GUIDED_RATE_HZ), identified_urdf=urdf)
        print(f"控制频率 {ctrl.rebotarm.rate:g} Hz  模型 {urdf}  MIT 参数 硬件配置", flush=True)
    else:
        ctrl = b601_interactive.tuned_controller(cls, urdf, profile)
    tuning = ctrl.mit_profile_sha256[:12] if profile is not None else "硬件配置"
    print(f"PolicyIK 重力补偿 · RS · 拖动 Kp {ctrl.GUIDE_KP:g} / Kd {ctrl.GUIDE_KD:g}"
          f" · 过渡 {ctrl.TRANSITION_S:g} s · 模型 {ctrl.dynamics.urdf_sha256[:12]}"
          f" · 调参 {tuning}", flush=True)
    return ctrl


def show_torque(tau):
    print("重力前馈 J1–J6 (N·m) " + " ".join(f"{v:+.3f}" for v in tau), flush=True)


def _record_exit(ctrl, started, command, error, log_dir, number, guide_report):
    """Write after disconnect. No disk I/O or extra CAN polling in the servo."""
    path = log_dir / f"{started:%Y%m%d-%H%M%S-%f}-guide{number}.json"
    try:
        info = dict(started=started.isoformat(), ended=datetime.now().isoformat(),
                    exit_command=command, home_confirmed=ctrl.home_confirmed,
                    home_attempts=ctrl.home_attempts, home_issue=ctrl.home_issue, error=error,
                    home=None if ctrl.last_home is None else ctrl.last_home.report(),
                    rate_hz=ctrl.rebotarm.rate, urdf_sha256=ctrl.dynamics.urdf_sha256,
                    mit_profile_sha256=ctrl.mit_profile_sha256,
                    last_measured_rad=ctrl._last_q.tolist() if ctrl._tick_stamp else None,
                    guide_events=[dict(time_s=t, reason=reason, q_rad=q)
                                  for t, reason, q in ctrl.guide_events])
        if guide_report is not None:
            info.update(guide_report())
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        print(f"案例 {number} 退出记录 {path}", flush=True)
    except (OSError, TypeError, ValueError) as exc:
        print(f"案例 {number} 退出记录未写入，{exc}", file=sys.stderr)


def _prepare_return(ctrl):
    # Do not queue an automatic move that might start later, while the
    # operator is still supporting the arm. Retry only on an explicit q.
    while True:
        try:
            with b601_exit._defer_interrupt():
                ctrl.hold_for_return()
            return
        except GuideSupport as exc:
            print(f"{exc}，没有启动回零。", flush=True)
            b601_exit._retry(ctrl, support=True)
        except KeyboardInterrupt:
            b601_exit._retry(ctrl)


def run_guided(ctrl, interact, log_dir, number, *, guide_report=None):
    started = datetime.now()
    command = error = None
    try:
        try:
            ctrl.start()
            try:
                command = interact(ctrl)
            except KeyboardInterrupt:
                command = "Ctrl+C"
            _prepare_return(ctrl)
            print("正在回零，六轴实测均在 ±1° 内后失能。", flush=True)
            try:
                b601_exit.operator_home(ctrl)
            except KeyboardInterrupt:
                if not ctrl.home_confirmed:
                    raise
        finally:
            b601_exit.disconnect(ctrl)
        fault = ctrl.last_error or ctrl.rebotarm.temperature_stop_reason or ctrl.rebotarm.control_loop_error
        if fault or not ctrl.home_confirmed:
            raise RuntimeError(fault or "未确认回零")
    except BaseException as exc:
        error = str(exc) or type(exc).__name__
        raise
    finally:
        _record_exit(ctrl, started, command, error, log_dir, number, guide_report)
    print("六轴回零已确认，已断开。")


def run_basic(ctrl):
    """Preserve subset selection and the legacy controller's own home procedure."""
    robot = ctrl.rebotarm
    ctrl.start()
    try:
        print("原版重力补偿 · q 或 Ctrl+C 尝试回零", flush=True)
        try:
            while robot.control_loop_active and not robot.temperature_stop_reason:
                if select.select([sys.stdin], [], [], .1)[0]:
                    line = sys.stdin.readline()
                    if not line or line.strip().lower() in {"q", "quit", "exit"}:
                        break
        except KeyboardInterrupt:
            pass
        if robot.temperature_stop_reason or robot.control_loop_error or not robot.control_loop_active:
            raise RuntimeError(robot.temperature_stop_reason or robot.control_loop_error or "控制循环已停止")
        with b601_exit._defer_interrupt():
            ctrl.end()
        ctrl.safe_home()
        if robot.temperature_stop_reason:
            raise RuntimeError(robot.temperature_stop_reason)
    finally:
        with b601_exit._defer_interrupt():
            robot.disconnect()


def main(argv, description, make_controller, run_guided):
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--check-only", action="store_true", help="离线核对参数，不连接设备")
    args = parser.parse_args(argv)
    ctrl = make_controller()
    guided = isinstance(ctrl, PolicyIKHandGuiding)
    if args.check_only:
        if guided:
            ctrl._prepare_geometry()
            tau = ctrl.dynamics.gravity(np.zeros(6))
        else:
            ctrl._resolve_params(ctrl.rebotarm.arm.num_joints)
            tau = ctrl._gravity_comp_torque(np.zeros(6))
        print("离线零位，未连接设备。")
        show_torque(tau)
        return 0

    print("即将使能。启动和拖动时请托稳空载机械臂，避开夹点，备好零位承托，确保回程净空，急停可用。", flush=True)
    if guided:
        run_guided(ctrl)
    else:
        run_basic(ctrl)
    return 0
