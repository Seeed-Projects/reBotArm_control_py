"""Compare supported gravity trials or collect a separate position-held survey."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from itertools import groupby
from pathlib import Path
import re
import sys

import numpy as np
import pinocchio as pin
from motorbridge import CallError

from tools.diagnostics import torque_diagnostics as diag
from tools.identification.gravity_route import BidirectionalRoute, SurveyRoute
from reBotArm_control_py.kinematics import compute_fk, pad_q_for_model


POSES = {
    "near_zero": "接近零位",
    "middle": "中间工作位",
    "reach": "前伸",
    "wrist_up": "手腕上仰",
    "wrist_down": "手腕下俯",
}
MIN_STABLE_S = .5
AUTO_COLUMNS = {"command_nm": "gravity_ff_nm", "previous_command_nm": "previous_gravity_ff_nm",
                "residual_nm": "feedback_minus_ff_nm"}


def stable_batches(records, phase="gravity"):
    """Use a single contiguous, time-aligned plateau, never pool separate poses."""
    batches = [records[i:i + 6] for i in range(0, len(records), 6)]

    def eligible(batch):
        return len(batch) == 6 and all(
            row["phase"] == phase and row["residual_nm"] is not None for row in batch
        )

    def span(block):
        return block[-1][0]["sample_s"] - block[0][0]["sample_s"] if block else 0.

    blocks = (list(group) for valid, group in groupby(batches, eligible) if valid)
    best = max(blocks, key=span, default=[])
    if span(best) < MIN_STABLE_S:
        raise ValueError(f"连续稳定数据不足 {MIN_STABLE_S:g} 秒，仅保留原始记录")
    return best


def summarize(records, model, frame, *, target=None):
    stable = stable_batches(records, "gravity" if target is None else "hold")
    if target is None:
        baseline = [row["position_rad"] for row in records if row["phase"] == "baseline"]
        initial = np.median(np.reshape(baseline, (-1, 6)), axis=0)
    else:
        initial = target
    angles = np.array([[row["position_rad"] for row in batch] for batch in stable])
    settled = np.median(angles, axis=0)
    span = stable[-1][0]["sample_s"] - stable[0][0]["sample_s"]
    start_xyz, start_rot, _ = compute_fk(model, pad_q_for_model(model, initial), frame)
    xyz, rot, _ = compute_fk(model, pad_q_for_model(model, settled), frame)
    delta = 1000 * (xyz - start_xyz)
    angle = np.degrees(np.linalg.norm(pin.log3(start_rot.T @ rot)))
    shared = dict(frame=frame, stable_batches=len(stable), stable_s=span, hz=(len(stable) - 1) / span,
                  dx_mm=delta[0], dy_mm=delta[1], dz_mm=delta[2],
                  shift_mm=np.linalg.norm(delta), rotation_deg=angle)
    stats = []
    for i, group in enumerate(zip(*stable)):
        def series(key):
            return np.array([row[key] for row in group])

        stats.append(dict(
            joint=group[0]["joint"], motor=group[0]["model"],
            start_deg=np.degrees(initial[i]), settled_deg=np.degrees(settled[i]),
            shift_deg=np.degrees(settled[i] - initial[i]),
            stable_ptp_deg=np.degrees(np.ptp(angles[:, i])),
            command_nm=np.median(series("previous_command_nm")),
            feedback_nm=np.median(series("feedback_nm")),
            residual_nm=np.median(series("residual_nm")),
            residual_std_nm=np.std(series("residual_nm")),
            iq_filtered_a=(None if group[0]["iq_filtered_a"] is None
                           else np.median(series("iq_filtered_a"))),
            mos_c=np.median(series("mos_c")), **shared))
    if target is not None:
        for row in stats:
            row["target_deg"] = row.pop("start_deg")
            row["gravity_ff_nm"] = row.pop("command_nm")
            row["feedback_minus_ff_nm"] = row.pop("residual_nm")
            row["feedback_minus_ff_std_nm"] = row.pop("residual_std_nm")
    return stats


def show_summary(path, *, auto=False):
    if not path.exists():
        print("尚无有效记录。")
        return
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        if auto:
            print("自动保持 · 末端偏移相对目标。反馈减重力前馈含位置保持作用，不等于纯力矩跟踪误差。")
        print("姿态 / 时间             稳定秒数   末端偏移 mm    J3 偏移°   J4 稳态°    各轴反馈减前馈中位数 J1 至 J6 (N·m)")
        prior_angles = {}
        for _, run in groupby(rows, key=lambda r: (r["source"], r["pose"])):
            joints = list(run)
            if [r["joint"] for r in joints] != [f"joint{i}" for i in range(1, 7)]:
                raise ValueError(f"汇总文件中存在不完整的六轴记录 · {path}")
            row = joints[0]
            pose = row["pose"]
            angles = np.array([float(r["settled_deg" if auto else "start_deg"]) for r in joints])
            error_key = "feedback_minus_ff_nm" if auto else "residual_nm"
            errors = "  ".join(f"{float(r[error_key]):+.3f}" for r in joints)
            print(f"{pose:<11} {row['time'][5:19]}  {float(row['stable_s']):5.2f}"
                  f"   {float(row['shift_mm']):7.2f}     {float(joints[2]['shift_deg']):+.3f}"
                  f"    {float(joints[3]['settled_deg']):+.3f}    {errors}")
            for label, other in prior_angles.items():
                if label != pose and np.max(np.abs(angles - other)) < 1.:
                    print(f"  提醒 · {pose} 和 {label} 的六轴角度相差均不足 1°，请核对姿态。")
            prior_angles[pose] = angles
    print("未采集的标签 · " + ("、".join(p for p in POSES if p not in prior_angles) or "无"))
    print(f"汇总 · {path}")


def compare_pairs(stats):
    """Pair only matching trials from the same acquisition and joint."""
    indexed = {(r["source"], r["repeat"], r["joint"], r["direction"]): r for r in stats}
    pairs = []
    for inc in stats:
        if inc["direction"] != "inc":
            continue
        dec = indexed[inc["source"], inc["repeat"], inc["joint"], "dec"]
        # Both displacements are relative to the same target, in the same frame.
        gap = np.linalg.norm([inc[k] - dec[k] for k in ("dx_mm", "dy_mm", "dz_mm")])
        row = {k: inc[k] for k in ("source", "time", "gravity_model", "gravity_file",
                                   "center", "approach_joint", "repeat",
                                   "joint", "target_deg", "frame")}
        for key in ("shift_deg", "feedback_nm", "gravity_ff_nm", "feedback_minus_ff_nm"):
            row[f"inc_{key}"] = inc[key]
            row[f"dec_{key}"] = dec[key]
            row[f"diff_{key}"] = inc[key] - dec[key]
        row.update(inc_shift_mm=inc["shift_mm"], dec_shift_mm=dec["shift_mm"], gap_mm=gap)
        pairs.append(row)
    return pairs


def show_pairs(path):
    if not path.exists():
        print("尚无有效双向记录。")
        return
    with path.open(encoding="utf-8", newline="") as stream:
        for _, run in groupby(csv.DictReader(stream), key=lambda r: r["source"]):
            rows = []
            for _, group in groupby(run, key=lambda r: r["repeat"]):
                joints = list(group)
                if [r["joint"] for r in joints] != [f"joint{i}" for i in range(1, 7)]:
                    raise ValueError(f"配对文件中存在不完整的六轴记录 · {path}")
                rows.extend(r for r in joints if r["joint"] == r["approach_joint"])
            if not rows:
                raise ValueError(f"缺少接近关节的配对记录 · {path}")
            first = rows[0]
            print(f"{first['time']} · {first['center']} · {first['joint']} · 递增 / 递减，差值为递增减递减")
            print("轮次   角度误差 (°)      保持反馈 (N·m)    末端误差 (mm)    两落点间距 (mm)")
            for r in rows:
                print(f"{r['repeat']:>3}  {float(r['inc_shift_deg']):+.3f}/{float(r['dec_shift_deg']):+.3f}"
                      f"    {float(r['inc_feedback_nm']):+.3f}/{float(r['dec_feedback_nm']):+.3f}"
                      f"     {float(r['inc_shift_mm']):.2f}/{float(r['dec_shift_mm']):.2f}"
                      f"          {float(r['gap_mm']):.2f}")

            def values(key):
                return [float(r[key]) for r in rows]

            print(f"配对中位数 · 角度差 {np.median(values('diff_shift_deg')):+.3f}° · "
                  f"反馈力矩差 {np.median(values('diff_feedback_nm')):+.3f} N·m · "
                  f"末端间距 {np.median(values('gap_mm')):.2f} mm")
            if len(rows) > 1:
                print(f"同方向重复角度极差 · 递增 {np.ptp(values('inc_shift_deg')):.3f}° · "
                      f"递减 {np.ptp(values('dec_shift_deg')):.3f}°")
    print(f"六轴配对结果 · {path}")


def append_stats(path, stats):
    with path.open("a+", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stats[0]))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerows(stats)


def collect(hardware, args, folder, cfg, joints, model, channel, program=None):
    frame = cfg["end_effector_frame"]
    stamp = datetime.now()
    label = f"{args.pose}_j{args.joint}" if args.bidirectional else args.pose or "auto"
    raw = folder / f"{stamp:%Y%m%d_%H%M%S_%f}_{label}.csv"
    summary = folder / "summary.csv"
    meta = dict(hardware=hardware, session=args.session, pose=args.pose, channel=channel,
                time=stamp.isoformat(timespec="seconds"), source=raw.name,
                dynamics="rs_identified" if hardware == "rs" else "dm_urdf",
                gravity_model=cfg["gravity_model"], gravity_file=cfg["gravity_file"])
    records = []
    folder.mkdir(parents=True, exist_ok=True)
    with raw.open("x", newline="", encoding="utf-8") as stream:
        print(f"本轮原始数据 · {raw}", flush=True)
        try:
            diag.acquire(cfg, joints, model, channel, args, records, verify_disabled=True, program=program)
        finally:
            # No file writes or kinematics postprocessing in the motor loop.
            for row in records:
                if program:
                    for field in ("target_rad", "kp", "kd"):
                        row.setdefault(field, None)
                    if hardware == "rs":
                        rejected = row.setdefault("rejected_mech_pos_rad", None)
                        if rejected is not None:
                            print(f"{row['joint']} 丢弃异常 mechPos {rejected:g} rad，"
                                  f"复读 {row['position_rad']:g} rad 已与新状态帧核对。")
                row.update({**meta, "pose": row.get("pose", None if program else args.pose)})
                if args.bidirectional:
                    info = program.trials.get(row["pose"], {})
                    row.update(center=args.pose, approach_joint=f"joint{args.joint}",
                               repeat=info.get("repeat"), direction=info.get("direction"),
                               offset_deg=info.get("offset_deg"))
            diag.write_samples(records, stream, names=AUTO_COLUMNS if program else None)

    if program:
        if program.cancelled:
            raise RuntimeError("已提前结束，本轮仅保留原始记录")
        stats = []
        for name, info in program.trials.items():
            trial = [row for row in records if row["pose"] == name]
            stats.extend({**meta, **r, "pose": name, **info}
                         for r in summarize(trial, model, frame, target=program.poses[name]))
    else:
        stats = [{**meta, **r} for r in summarize(records, model, frame)]
    append_stats(summary, stats)
    if args.bidirectional:
        pairs = folder / "pairs.csv"
        append_stats(pairs, compare_pairs(stats))
        show_pairs(pairs)
        return
    if not program:
        print("各轴稳定角度 (°) ·", np.round([row["settled_deg"] for row in stats], 3))
        print("相对失能基线 (°) ·", np.round([row["shift_deg"] for row in stats], 3))
        print(f"末端相对基线变化 · {stats[0]['shift_mm']:.2f} mm，{stats[0]['rotation_deg']:.2f}°")
    show_summary(summary, auto=args.auto)


def main(hardware):
    parser = argparse.ArgumentParser(description=f"{hardware.upper()} 纯重力单姿态采集或自动多姿态位置保持采集")
    diag.add_gravity_option(parser, hardware)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gravity", action="store_true", help="基线采完后使能并进行一轮重力补偿")
    mode.add_argument("--summary", action="store_true", help="离线查看本组多姿态汇总")
    mode.add_argument("--dry-run", action="store_true", help="离线核对型号、模型和接口")
    route = parser.add_mutually_exclusive_group()
    route.add_argument("--auto", action="store_true", help="预览并确认后自动运动、定点采集并返回起点")
    route.add_argument("--bidirectional", action="store_true", help="从目标两侧各偏 5° 重复接近，采集后返回起点")
    parser.add_argument("--joint", type=int, choices=(2, 3, 4), help="双向接近的关节，默认 4")
    parser.add_argument("--repeats", type=int, choices=range(1, 6), help="双向采集轮数，每轮两次，默认 3")
    parser.add_argument("--count", type=int, choices=range(2, 6), help="自动采集前几个点，默认全部五点")
    parser.add_argument("--pose", choices=POSES, help="手动姿态标签，或双向自动采集目标 middle（默认）或 reach")
    parser.add_argument("--session", default="default", help="分组名称，建议每台实机使用独立分组")
    parser.add_argument("--channel", help="覆盖 CAN 接口或 DM 串口")
    parser.add_argument("--duration", type=float, default=5., help="每次稳定采集秒数，1 至 60，默认 5")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.session):
        parser.error("分组名只允许 1 至 64 位英文字母、数字、下划线和短横线")
    if not 1 <= args.duration <= 60:
        parser.error("--duration 需在 1 至 60 秒之间")
    if args.auto and args.pose:
        parser.error("--auto 不接受手动姿态标签")
    if args.bidirectional:
        if args.gravity or args.pose not in (None, "middle", "reach"):
            parser.error("--bidirectional 仅支持 middle 或 reach，不能与 --gravity 同用")
        args.pose = args.pose or "middle"
        args.joint = args.joint or 4
        args.repeats = args.repeats or 3
    elif args.joint is not None or args.repeats is not None:
        parser.error("--joint 和 --repeats 仅适用于 --bidirectional")
    if not args.auto and args.count is not None:
        parser.error("--count 只适用于 --auto")
    if not any((args.gravity, args.auto, args.bidirectional, args.summary, args.dry_run)):
        parser.error("请选择 --auto、--bidirectional、--gravity、--dry-run 或 --summary")
    if args.gravity and not args.auto and not args.pose:
        parser.error("请用 --pose 标记已支撑好的当前姿态")
    session = Path("logs") / "gravity_survey" / hardware / args.session
    mode = "auto" if args.auto else "bidirectional" if args.bidirectional else ""
    folder = session / args.gravity_model / mode
    try:
        if args.summary:
            # Older sessions only used RS dynamics or the DM URDF and lack model columns.
            filename = "pairs.csv" if args.bidirectional else "summary.csv"
            if (args.gravity_model in ("dynamics", "dm_urdf") and not (folder / filename).exists()
                    and (session / mode / filename).exists()):
                folder = session / mode
                print("读取旧版汇总。")
            print(f"重力模型 · {args.gravity_model}")
            if args.bidirectional:
                show_pairs(folder / "pairs.csv")
            else:
                show_summary(folder / "summary.csv", auto=args.auto)
            return 0
        cfg, joints, model = diag.load_setup(hardware, args.gravity_model)
        if not model.existFrame(cfg["end_effector_frame"]):
            raise ValueError(f"末端帧不存在 · {cfg['end_effector_frame']}")
        channel = args.channel or cfg["channel"]
        source = "RS 辨识模型，记录滤波 Iq" if hardware == "rs" else "DM URDF，Iq 留空"
        print(f"{hardware.upper()} · {channel} · {source} · 分组 {args.session}")
        program = None
        if args.bidirectional:
            program = BidirectionalRoute(hardware, cfg, joints, model, args.duration,
                                         args.pose, args.joint, args.repeats)
        elif args.auto:
            program = SurveyRoute(hardware, cfg, joints, model, args.duration, args.count or 5)
        if args.dry_run:
            if program:
                print("离线预览，假设六轴均在零位。")
                program.plan(np.zeros(6))
            else:
                print("当前姿态标签 ·", "、".join(f"{p}（{label}）" for p, label in POSES.items()))
            return 0
        if not sys.stdin.isatty():
            parser.error("实机采集需要现场交互终端")
        if program:
            args.gravity = True
            count = 2 * args.repeats if args.bidirectional else len(program.names)
            print(f"自动运动 · {count} 次采集，每次稳定保持 {args.duration:g} 秒。确认前不使能。")
        else:
            print(f"当前姿态 · {POSES[args.pose]}，满额补偿 {args.duration:g} 秒。不会自动换姿态或回零。")
            print("请保持空夹爪、全程可靠支撑，不要推拉。异常或 Ctrl+C 可能直接失能。", flush=True)
        collect(hardware, args, folder, cfg, joints, model, channel, program)
    except KeyboardInterrupt:
        print("采集中断，请保持支撑并确认六轴失能。", file=sys.stderr)
        return 130
    except (CallError, RuntimeError, ValueError, OSError, EOFError) as error:
        print(f"采集或汇总失败 · {error}", file=sys.stderr)
        return 1
    return 0
