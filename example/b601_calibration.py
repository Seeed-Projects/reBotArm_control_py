"""Local B601 acquisition entry points. No hardware I/O unless --real is explicit."""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np

from example.b601_exit import disconnect, operator_home
from reBotArm_control_py.actuator import RebotArm, load_cfg
from reBotArm_control_py.calibration.archive import TrialLog, check_destination, publish, refit
from reBotArm_control_py.calibration.procedure import (
    calibrate, gain_axes, initial_values, offline_profile, plan, tune,
)
from reBotArm_control_py.calibration.session import CalibrationController


def options(example, argv=None):
    raw = example == 13
    name = "13 · 双向齿槽力矩标定" if raw else "14 · 摩擦校验、谐波倍率和 MIT 闭环自动调参"
    p = argparse.ArgumentParser(description=f"{name}。默认离线检查，只有 --real 会使能并运动。",
                               allow_abbrev=False, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    machine = p.add_mutually_exclusive_group(required=True)
    machine.add_argument("--arm", choices=("rs", "dm"), help="使用本仓库配置，RS 250 Hz、DM 200 Hz")
    machine.add_argument("--config", help="本仓库硬件 YAML，沿用其中的频率")
    p.add_argument("--control-mode", choices=("mit",), help="本功能需要 MIT，DM 请明确指定")
    p.add_argument("--identified-urdf", type=Path, required=True, help="本机融合 URDF 或兼容的 Hopcan 辨识文件")
    p.add_argument("--joints", type=int, choices=range(1, 7), nargs="+", default=list(range(1, 7)),
                   help="参与采集的关节编号")
    p.add_argument("--speed-deg-s", type=float, help="13 慢扫默认 6，14 中速默认 RS 15、DM 22")
    p.add_argument("--output", type=Path, help="另存至此文件，默认与输入同目录")
    p.add_argument("--log-dir", type=Path, default=Path("logs/b601_calibration"), help="每次采集单独建目录")
    p.add_argument("--start-deg", type=float, nargs=6, help="离线预演初始角，单位度")
    p.add_argument("--no-backup", action="store_true", help="覆盖已有的派生输出文件时不另存旧版本")
    p.add_argument("--dry-run", action="store_true", help="不发布新参数。与 --real 同用仍然会运动并记录")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--check-only", action="store_true", help="仅检查加载、进场、扫动和回零路径")
    action.add_argument("--real", action="store_true", help="连接真机，使能并自动运行全流程，正常结束回零")
    if raw:
        action.add_argument("--refit", type=Path, help="只读取本仓库 13 的完整双向记录重新拟合")
    else:
        action.add_argument("--offline-only", action="store_true", help="仅计算阶段 1 初值")
        p.add_argument("--apply", action="store_true", help="配合 --offline-only 另存离线初值")
        p.add_argument("--mit-profile", type=Path, help="以本模型之前的调参 YAML 为当前参数")
        p.add_argument("--from-current", action="store_true", help="从当前增益开始搜索，跳过初值对照")
        p.add_argument("--skip-friction", action="store_true", help="跳过阶段 2A")
        p.add_argument("--skip-gains", action="store_true", help="跳过阶段 2B")
        p.add_argument("--single-speed", action="store_true", help="阶段 2B 仅测试中速")
    a = p.parse_args(argv)
    # Example 13 sweeps in the requested order, 14 tunes in joint order.
    a.axes = list(dict.fromkeys(j-1 for j in a.joints)) if raw else sorted({j-1 for j in a.joints})
    if a.start_deg is not None and (a.real or not np.isfinite(a.start_deg).all()):
        p.error("--start-deg 只接受离线预演的六个有限角度")
    if not raw:
        if a.skip_gains and a.skip_friction:
            p.error("不可同时跳过两个真机阶段。只做估算请用 --offline-only")
        if a.apply and not a.offline_only:
            p.error("--apply 仅与 --offline-only 一起使用")
    if a.arm:
        a.config = f"rebotarm_{a.arm}.yaml"
    elif Path(a.config).is_file():
        a.config = str(Path(a.config).resolve())
    cfg = load_cfg(a.config)
    variant = {"gripper_end": "rs", "end_link": "dm"}.get(cfg["end_effector_frame"])
    if not variant or (a.arm and a.arm != variant):
        p.error("需要匹配机型的本仓库 B601 硬件配置")
    if (a.control_mode or cfg["arm_control_mode"]) != "mit":
        p.error("该配置默认非 MIT，请确认机型并明确指定 --control-mode mit")
    a.rate = (250. if variant == "rs" else 200.) if a.arm else cfg["rate"]
    a.arm = variant
    if a.speed_deg_s is None:
        a.speed_deg_s = 6. if raw else (15. if variant == "rs" else 22.)
    low, high = (2., 15.) if raw else (10., 45.)
    if not low <= a.speed_deg_s <= high:
        p.error(f"--speed-deg-s 范围为 {low:g} 至 {high:g} °/s")
    source = a.identified_urdf = a.identified_urdf.expanduser()
    suffix = ".ripple.urdf" if raw else (".initial.mit.yaml" if a.offline_only else ".mit.yaml")
    if not raw and not a.offline_only and a.mit_profile:
        suffix = ".retuned.mit.yaml"
    a.output = (a.output or source.with_suffix(suffix)).expanduser()
    if a.output.resolve() == source.resolve() or a.output.suffix.lower() not in (
            (".urdf",) if raw else (".yaml", ".yml")):
        p.error("请使用新的输出文件，13 输出 URDF，14 输出 YAML")
    return a


def _save(ctrl, args, result):
    if ctrl.calibrating:
        for axis, fit in result.items():
            fit.require_accepted(axis)
    if args.dry_run:
        print("未发布参数文件（--dry-run）")
        return None
    return publish(ctrl, args.identified_urdf, result, args.output, not args.no_backup)


def acquire(ctrl, args, paths, park_time, estimates):
    if not args.dry_run:
        check_destination(ctrl, args.identified_urdf, args.output)
    log = TrialLog(args.log_dir, ctrl, args)
    print("真机将自动使能、移到基准姿态并扫动。正常结束回零，故障不追加回零。"
          + ("采集中 Ctrl+C 取消并尝试回零，回零中 Ctrl+C 请求保持。"
             if ctrl._trim.feedback_hold else "中断跳过自动回零。"), flush=True)
    try:
        log.status("acquiring")
        try:
            if not ctrl.calibrating and not args.skip_friction:
                ctrl.prepare_baseline(args.axes)
            try:
                ctrl.begin()
                if ctrl.calibrating:
                    result = calibrate(ctrl, paths, log)
                else:
                    result = tune(ctrl, paths, estimates, args, log)
                    log.note("profile", **asdict(result))
                print("测量完成，正在回零。", flush=True)
                log.note("home")
            except KeyboardInterrupt:
                if ctrl.operator_return:
                    operator_home(ctrl, cancelled=True)
                raise
            if ctrl.operator_return:
                operator_home(ctrl)
            else:
                ctrl.park(park_time)
        finally:
            disconnect(ctrl)
        reason = ctrl.last_error or ctrl.rebotarm.temperature_stop_reason or ctrl.rebotarm.control_loop_error
        if reason:
            raise RuntimeError(str(reason))
        digest = _save(ctrl, args, result)
        log.status("completed", output=str(args.output) if digest else None, output_sha256=digest,
                   home_confirmed=ctrl.home_confirmed if ctrl._trim.feedback_hold else None,
                   home_attempts=ctrl.home_attempts, home_issue=ctrl.home_issue)
        print("采集完成，控制器已退出。")
    except BaseException as exc:
        log.failed(ctrl, exc)
        raise


def run(example, args):
    if not args.identified_urdf.is_file():
        previous = ("静态和动态辨识全部完成后才会导出融合 URDF。若采集中断，请先用原会话 --resume 续采。"
                    if example == 13 else "请核对上一步齿槽标定是否完成，以及实际导出的 URDF 路径。")
        raise ValueError(f"找不到输入模型 {args.identified_urdf}。{previous}未连接设备。")
    robot = RebotArm(args.config, rate=args.rate)
    ctrl = CalibrationController(robot, args.identified_urdf, calibrating=example == 13,
                                 mit_profile=getattr(args, "mit_profile", None))
    print(f"B601-{args.arm.upper()} MIT {args.rate:g} Hz    {ctrl.dynamics.urdf_kind}    "
          f"SHA256 {ctrl.dynamics.urdf_sha256[:12]}\n输入 {args.identified_urdf}\n输出 {args.output}", flush=True)
    if ctrl.calibrating and args.refit:
        _save(ctrl, args, refit(args.refit, ctrl, args.axes))
        return
    estimates = None
    if not ctrl.calibrating:
        estimates = initial_values(ctrl, args.axes)
        args.gain_axes = gain_axes(ctrl.profile, estimates, args)
        if args.offline_only:
            if args.apply:
                if len(args.gain_axes) != len(args.axes):
                    raise ValueError("所选关节中有无法参与 2B 的轴，未写入离线估算")
                _save(ctrl, args, offline_profile(ctrl, estimates, args.axes))
            print("离线估算完成，未连接设备。")
            return
        if args.real and args.skip_friction and not args.gain_axes:
            raise ValueError("没有可执行的调参步骤，未连接设备")
        if not args.skip_friction and not any(ctrl._drive.terms):
            print("输入没有有效谐波。阶段 2A 将使用 6/20 °/s 双速摩擦校验。")
    paths, park_time = plan(ctrl, args)
    if not args.real:
        print("离线路径检查通过，未连接设备。")
        return
    acquire(ctrl, args, paths, park_time, estimates)


def main(example, argv=None):
    try:
        args = options(example, argv)
        run(example, args)
    except KeyboardInterrupt as exc:
        print(f"{str(exc) or '已中断，回零未确认'}。请检查设备状态和支撑。", file=sys.stderr)
        return 130
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        print(f"未完成，{exc}", file=sys.stderr)
        return 1
    return 0
