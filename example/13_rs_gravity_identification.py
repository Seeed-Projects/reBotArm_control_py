#!/usr/bin/env python3
"""B601-RS empty-gripper static and dynamic identification with the original Hopcan scripts."""

import argparse
from contextlib import ExitStack
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
from datetime import datetime
import time

import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from example import rs_dynamic_identification as dynamic
from example.rs_dynamic_identification import BatchRestCheckFailed, RestCheckFailed
from example.rs_urdf_export import publish, urdf_path
from reBotArm_control_py.actuator import load_cfg
from reBotArm_control_py.dynamics.identified_rs import DEFAULT_RS_IDENTIFICATION, load_identified_rs_model
from reBotArm_control_py.dynamics.static_rs import STATIC_RS_FITS, load_custom_rs_gravity, load_rs_static_gravity, read_rs_fit
from reBotArm_control_py.kinematics import load_robot_model

UPSTREAM = ROOT / "third_party/hopcan_static"
PLAN = ROOT / "example/data/rs_static_121.csv"
PLAN_DIGEST = "aa72da38df271a8805f22b0bfe25bf46139f95fccb53afdf71147922801c001e"
JOINTS = [f"joint{i}" for i in range(1, 7)]
HEADER = ["timestamp"] + [prefix + name for prefix in ("", "t_", "dir_") for name in JOINTS]
PLAN_HEADER = ["order", "source_index"] + ["q_" + name for name in JOINTS]
TARGETS = set(range(1, 122))
MAX_STALLED_ROUNDS = 3
ENV = dict(os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1",
           PYTHONDONTWRITEBYTECODE="1")


def check_rest(history, *, report=False):
    """Check motion over the window, independent of each motor's absolute angle."""
    span = np.ptp(history, axis=0)

    def describe(j):
        label = "J7（夹爪）" if j == 6 else f"J{j+1}"
        return f"{label} 末次 {history[-1][j]:+.4f}°，波动 {span[j]:.4f}°"

    if report:
        for j in range(len(span)):
            print(describe(j), flush=True)
    bad = np.flatnonzero(span >= .25)
    if bad.size:
        details = "，".join(describe(j) for j in bad)
        raise RestCheckFailed(f"未停稳，七轴波动须小于 0.25°。{details}。已停止，请核对设备与承托。")


def read_routes():
    # Keep each original approach and return path, even for retries. A zero
    # pose_id is a historical waypoint or a target excluded from the 121 fit.
    text = PLAN.read_text(encoding="utf-8")
    if sha256(text.encode()).hexdigest() != PLAN_DIGEST:
        raise ValueError("121 姿态路线校验失败")
    routes = {}
    for row in csv.DictReader(io.StringIO(text)):
        routes.setdefault(row["route"], []).append(row)
    return routes


def check_disabled(channel, *, report=False, entry=None):
    """Check fresh, stationary feedback including the gripper. No enable commands."""
    from motorbridge import Controller

    if entry is not None:
        from reBotArm_control_py.trajectory.collision import CollisionChecker
        # Build meshes before sampling so loading them does not age the feedback.
        guard = CollisionChecker(load_cfg("rebotarm_rs.yaml")["urdf_path"])
    bus = Controller(channel)
    motors, history = [], []
    hottest = 0.
    with ExitStack() as cleanup:
        cleanup.callback(bus.close)
        for i in range(1, 8):
            motor = bus.add_robstride_motor(i, 0xfd, "rs-06" if i <= 3 else "rs-00")
            motors.append(motor)
            cleanup.callback(motor.robstride_set_active_report, False)
            motor.robstride_set_active_report(True)
        for _ in range(10):
            previous = [m.get_state_snapshot() for m in motors]
            deadline = time.monotonic() + .35
            while True:
                batch = [m.get_state_snapshot() for m in motors]
                if all(s and s.feedback_age_s < .05 and
                       (not p or s.feedback_sequence > p.feedback_sequence)
                       for s, p in zip(batch, previous)):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("无法确认七轴新反馈和失能状态")
                time.sleep(.002)
            angles = []
            for i, (motor, snapshot) in enumerate(zip(motors, batch), 1):
                s = snapshot.state
                if (s.status_code != 0 or (s.arbitration_id & 0x3fffff) != i * 256 + 253
                        or s.fault_code or motor.robstride_get_fault_report()[0]):
                    raise RuntimeError(f"J{i} 状态、地址或故障异常，无法确认失能")
                if not np.isfinite([s.pos, s.vel, s.torq, s.t_mos]).all() or s.t_mos <= 0:
                    raise RuntimeError(f"J{i} 反馈异常，温度 {s.t_mos} °C")
                hottest = max(hottest, s.t_mos)
                angles.append(np.degrees(s.pos))
            history.append(angles)
            time.sleep(.025)
    check_rest(history, report=report)
    if entry is not None and not guard.edge_clear(np.deg2rad(angles[:6]), entry):
        raise RuntimeError("从实测姿态到本批起点的路径存在模型碰撞，未启动采集器")
    print("确认七轴失能，角度 °", np.round(angles, 2), "温度 °C", [s.state.t_mos for s in batch])
    return hottest


def wait_until_ready(channel, *, entry=None):
    """Only retry heat automatically. Recheck all axes before enabling."""
    deadline = time.monotonic() + 600
    while True:
        hottest = check_disabled(channel, entry=entry)
        if time.monotonic() >= deadline:
            raise RuntimeError("冷却等待超时，停止本轮采集")
        if hottest < 60:
            return
        print(f"最高温度 {hottest:g} °C，失能冷却中。低于 60°C 且复查通过后自动启动，请保持净空。", flush=True)
        time.sleep(10)


def run_collector(channel, folder, rows):
    plan = folder / "plan.csv"
    with plan.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, PLAN_HEADER, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    cmd = [sys.executable, "src/rebot_arm_collect_data.py", "--model", "rs",
           "--transport", "pcan", "--channel", channel, "--plan", str(plan),
           "--out", str(folder / "raw.csv"), "--vmax", "0.30", "--max-poses", "0"]
    # The pinned plans start with Hopcan's positive, unclipped 0.10 rad approach.
    first = min(rows, key=lambda row: int(row["order"]))
    entry = np.array([float(first["q_" + joint]) for joint in JOINTS]) + .10
    run_motion(channel, folder, cmd, UPSTREAM, entry=entry)


def run_motion(channel, folder, cmd, source, *, entry=None):
    # Both pinned dynamic splits start at zero.
    wait_until_ready(channel, entry=np.zeros(6) if entry is None else entry)
    interrupted = False
    status = None

    def on_interrupt(*_):
        # The foreground child gets the same terminal SIGINT. Let its finally
        # block finish instead of subprocess.run killing it during the return.
        nonlocal interrupted
        interrupted = True

    # Write directly to disk so a terminal output error cannot close the
    # collector's stdout pipe during a move.
    log_path = folder / "collector.log"
    with log_path.open("xb") as log, log_path.open("rb") as monitor:
        previous = signal.signal(signal.SIGINT, on_interrupt)
        try:
            with subprocess.Popen(cmd, cwd=source, env=ENV, stdout=log, stderr=subprocess.STDOUT) as child:
                while child.poll() is None:
                    print(monitor.read().decode("utf-8", errors="replace"), end="", flush=True)
                    time.sleep(.15)
                print(monitor.read().decode("utf-8", errors="replace"), end="", flush=True)
                status = child.wait()
        finally:
            signal.signal(signal.SIGINT, previous)
            try:
                check_disabled(channel)
            except RestCheckFailed as exc:
                if status == 0 and not interrupted:
                    raise BatchRestCheckFailed(str(exc)) from exc
                raise
    if interrupted or status:
        raise RuntimeError(f"本批中断或异常退出（{status}），保留原始记录，不继续运动")


def read_pairs(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != HEADER:
            raise ValueError(f"{path} 需要 Hopcan 六轴双向静态 CSV")
        data = np.asarray(list(reader), dtype=float)
    if len(data) == 0:
        return np.empty((0, 2, 19))
    if (data.ndim != 2 or data.shape[1] != 19 or len(data) % 2 or not np.isfinite(data).all()
            or not np.all(data[:, 13:].reshape(-1, 2, 6) == [[-1], [1]])):
        raise ValueError(f"{path} 记录不完整、非有限或双向顺序错误")
    return data.reshape(-1, 2, 19)


def accept_batch(rows, folder, accepted):
    # Raw CSV does not carry k. Upstream only prints k for completed/skipped pairs.
    log = (folder / "collector.log").read_text(encoding="utf-8")
    events = re.findall(r"^k=(\d+) (成对写入|dir=[^\n]*跳过整对)", log, re.M)
    successes = [int(k) for k, event in events if event == "成对写入"]
    pairs = read_pairs(folder / "raw.csv")
    if ("收到 Ctrl+C" in log or not re.search(r"^finish$", log, re.M)
            or [int(k) for k, _ in events] != list(range(len(rows)))
            or len(successes) != len(pairs) or f"[采集] 完成 {len(pairs)} 个位姿" not in log):
        raise ValueError("原脚本未完成本批或记录与日志不符")
    for k, pair in zip(successes, pairs):
        row = rows[k]
        pose = int(row["pose_id"])
        if not pose or pose in accepted:
            continue
        q = pair[:, 1:7]
        target = [float(row["q_" + name]) for name in JOINTS]
        if np.abs(q - target).max() >= .35 or np.abs(q[0] - q[1]).max() >= .06:
            print(f"跳过姿态 {pose}，实测与指令或双向角差过大")
            continue
        accepted[pose] = pair


def save_pairs(path, pairs):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for pair in pairs:
            writer.writerows(pair)


def save_progress(work, accepted):
    save_pairs(work / "merged.csv", (accepted[k] for k in sorted(accepted)))
    missing = sorted(TARGETS - accepted.keys())
    (work / "missing.txt").write_text(" ".join(map(str, missing)))
    print(f"已采 {len(accepted)}/{len(TARGETS)} · 缺少 {len(missing)} 个，详见 missing.txt", flush=True)
    return missing


def checked_samples(folder, rows):
    """Bind a data-only checkpoint to the actual plan, ordered pairs and terminal log."""
    with (folder / "plan.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != PLAN_HEADER or list(reader) != [
                {key: row[key] for key in PLAN_HEADER} for row in rows]:
            raise ValueError("本批 plan.csv 与静态采集路线不符")
    if not (folder / "collector.log").read_text(encoding="utf-8").rstrip().endswith("\nfinish"):
        raise ValueError("本批没有正常结束的采集日志")
    samples = {}
    accept_batch(rows, folder, samples)
    digests = {name: sha256((folder / name).read_bytes()).hexdigest()
               for name in ("plan.csv", "raw.csv", "collector.log")}
    return samples, digests


def save_samples_only(folder, rows, accepted, reason):
    """Persist verified samples without certifying that the arm was parked."""
    samples, digests = checked_samples(folder, rows)
    with (folder / "samples_only.json").open("x", encoding="utf-8") as f:
        json.dump(dict(postcheck_passed=False, reason=reason, sha256=digests,
                       pose_ids=sorted(samples)), f, ensure_ascii=False, indent=2)
        f.write("\n")
    for pose, pair in samples.items():
        accepted.setdefault(pose, pair)
    save_progress(folder.parent, accepted)
    print("已保存本批有效数据。下次续采跳过已收齐的批次。", flush=True)


def resume_samples(channel, work, routes):
    """Read only checkpointed batches. Never assume an orphaned raw CSV is complete."""
    if (work / "session.txt").read_text() != f"{PLAN_DIGEST} {channel}":
        raise ValueError("采集路线或 CAN 通道与原会话不一致")
    accepted = {}
    partial_batches = []
    for folder in sorted(work.iterdir()):
        partial = folder / "samples_only.json"
        if not partial.is_file() and not (folder / "complete").is_file():
            continue
        name = folder.name.split("_")[-1]
        rows = routes[name]
        if partial.is_file():
            info = json.loads(partial.read_text(encoding="utf-8"))
            samples, digests = checked_samples(folder, rows)
            if (info.get("postcheck_passed") is not False or info.get("sha256") != digests
                    or info.get("pose_ids") != sorted(samples)):
                raise ValueError(f"{name} 采样文件与保存的记录不符")
            for pose, pair in samples.items():
                accepted.setdefault(pose, pair)
            partial_batches.append(name)
        else:
            accept_batch(rows, folder, accepted)
    if partial_batches:
        print(f"已恢复历史批次 {', '.join(partial_batches)} 的有效样本。原批后复查记录保留。")
    return accepted


def collect_round(channel, work, routes, accepted):
    """Run each original route at most once if it still contains a missing target."""
    for name, rows in routes.items():
        pending = {int(row["pose_id"]) for row in rows} - {0} - accepted.keys()
        if not pending:
            continue
        print(f"{name} · 原路线 {len(rows)} 个位置，含 {len(pending)} 个待采目标 · {channel}", flush=True)
        folder = work / (datetime.now().strftime("%Y%m%d%H%M%S%f") + "_" + name)
        folder.mkdir()
        try:
            run_collector(channel, folder, rows)
        except BatchRestCheckFailed as exc:
            save_samples_only(folder, rows, accepted, str(exc))
            raise
        accept_batch(rows, folder, accepted)
        (folder / "complete").touch()
        if not save_progress(work, accepted):
            return


def collect(channel, work, routes, resume, *, auto_real=False):
    if not resume:
        (work / "session.txt").write_text(f"{PLAN_DIGEST} {channel}")
    accepted = resume_samples(channel, work, routes)
    if accepted.keys() == TARGETS:
        return np.stack([accepted[k] for k in sorted(accepted)])
    print("仅适用原装空夹爪 B601-RS。原脚本将使能七轴，夹爪归零，自动运动并尝试回零失能。")
    print("请核对零位和路线，固定底座，备好零位承托和独立防坠，检查线缆，清空全程及回程。")
    print("原脚本直接操作电机，不经过案例 11/12 的 SDK 温控和运动保护。")
    print("现场须有人值守急停。Ctrl+C 会尝试回零，不能替代硬件急停。续采须为同一台、同一配置。")
    print(f"{channel} · 已采 {len(accepted)}/{len(TARGETS)} · 自动循环补采至采齐，连续 {MAX_STALLED_ROUNDS} 轮无新增则暂停。")
    print("批间回零失能或等待冷却后会自动重新使能，请保持净空，直至采集结束。")
    if not sys.stdin.isatty() or (not auto_real and input("现场就绪后输入 START 开始，其他输入暂停：").strip() != "START"):
        raise RuntimeError("采集已暂停")
    round_number = stalled = 0
    while accepted.keys() != TARGETS:
        round_number += 1
        before = len(accepted)
        print(f"第 {round_number} 轮 · 待采 {len(TARGETS) - before} 个目标", flush=True)
        collect_round(channel, work, routes, accepted)
        added = len(accepted) - before
        stalled = 0 if added else stalled + 1
        print(f"第 {round_number} 轮新增 {added} 组 · 连续无新增 {stalled}/{MAX_STALLED_ROUNDS}", flush=True)
        if stalled >= MAX_STALLED_ROUNDS:
            raise RuntimeError(f"连续 {stalled} 轮无新增，已暂停，未导出参数。"
                               f"缺少姿态 {sorted(TARGETS - accepted.keys())}，请检查后用 --resume 续采")
    return np.stack([accepted[k] for k in sorted(accepted)])


def fit(pairs, work, output, model):
    if not len(pairs):
        raise ValueError("没有有效姿态")
    q = pairs[:, :, 1:7]
    if (np.abs(q[:, 0] - q[:, 1]).max() >= .06 or np.any(q < model.lowerPositionLimit)
            or np.any(q > model.upperPositionLimit) or np.any(np.abs(pairs[:, :, 7:13]) > model.effortLimit)):
        raise ValueError("双向角差过大或反馈超出 RS 模型范围")
    positions = q.mean(axis=1)
    if len(np.unique(positions, axis=0)) != len(pairs):
        raise ValueError("存在重复姿态")
    data, zero = model.createData(), np.zeros(6)
    columns = [10 * i + j for i in range(6) for j in range(4)]
    design = np.vstack([pin.computeJointTorqueRegressor(model, data, p, zero, zero)[:, columns]
                        for p in positions])
    if np.linalg.matrix_rank(np.column_stack([design, np.tile(np.eye(6), (len(pairs), 1))])) != 16:
        raise ValueError("姿态覆盖不足，无法辨识 10 个重力基参数及 6 个偏置")
    dataset = work / "input.csv"
    save_pairs(dataset, pairs)
    subprocess.run([sys.executable, "src/identify_static.py", "--model", "rs",
                    "--method", "robust_wls", "--data-path", str(dataset),
                    "--results-dir", str(work)], check=True, env=ENV, cwd=UPSTREAM)
    result = work / "rs_static_robust_wls.npz"
    custom, digest = load_custom_rs_gravity(model, result)
    reference = load_rs_static_gravity(model, "static-121")
    measured = pairs[:, :, 7:13].mean(axis=1)
    print(f"{len(pairs)} 姿态训练集 RMSE（N·m），不代表独立验证或悬停效果")
    with (work / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "overall", *JOINTS])
        for name, gravity in (("static-121", reference), ("custom", custom)):
            errors = np.asarray([gravity(p) for p in positions]) - measured
            rms = np.sqrt(np.mean(errors ** 2, axis=0))
            overall = np.sqrt(np.mean(rms ** 2))
            writer.writerow([name, overall, *rms])
            print(f"{name} · 总体 {overall:.5f} · J1–J6 {rms.round(5)}")
    publish(model, result, output, ENV, expected_digest=digest)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-disabled", action="store_true",
                      help="仅连接 CAN 检查七轴失能反馈，临时开关主动上报，不使能、不运动、不写零点")
    mode.add_argument("--collect", "--static", action="store_true", help="静态采集，自动循环补采至 121 组")
    mode.add_argument("--all", action="store_true", help="先做静力学，再用本轮结果做动力学辨识")
    parser.add_argument("--auto-real", action="store_true",
                        help="与 --all 一起在现场终端启动真机，静态和动态间不询问，导出后退出")
    mode.add_argument("--dynamic", action="store_true", help="动态激励训练及验证，默认锁定内置 121 姿态重力")
    mode.add_argument("--export-urdf", nargs="?", type=Path, metavar="NPZ",
                      const=DEFAULT_RS_IDENTIFICATION.parent / "rs_static_121.npz",
                      help="已有静态或融合 NPZ 离线转成扩展 URDF，省略 NPZ 使用内置 121 版")
    mode.add_argument("--fit", type=Path, metavar="CSV", help="只拟合已有的 Hopcan RS 双向数据，不连接 CAN")
    mode.add_argument("--fit-dynamic", nargs=2, type=Path, metavar=("TRAIN", "VAL"),
                      help="离线融合已有 Hopcan RS 训练和验证记录 NPZ，不连接 CAN")
    parser.add_argument("--dry-run", action="store_true", help="仅预览计划，不连接 CAN（无模式时默认）")
    parser.add_argument("--resume", type=Path, metavar="DIR", help="续采静态会话，可与 --all 合用")
    parser.add_argument("--static-params", type=Path, help="为动态阶段指定本机静力学 NPZ")
    parser.add_argument("--hopcan-dir", type=Path, default=dynamic.HOPCAN_DIR,
                        help="Hopcan Parameter-Identification（main）根目录或其动力学子目录")
    parser.add_argument("--speed", type=float, default=.5, help="动态轨迹倍速，默认 0.5，最大 1")
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--output", type=Path, help="指定 .urdf 只导出单文件，指定 .npz 或默认时同时保留 NPZ")
    args = parser.parse_args()
    if args.auto_real and (not args.all or args.dry_run):
        parser.error("--auto-real 仅用于 --all 真机辨识，不可与离线预览合用")
    if args.check_disabled and (args.resume or args.dry_run or args.output):
        parser.error("--check-disabled 单独使用，可指定 --channel，不可与预览、续采或输出合用")
    if args.resume and (args.dynamic or args.fit or args.fit_dynamic or args.export_urdf):
        parser.error("--resume 仅用于静态采集或 --all")
    if args.static_params and not (args.dynamic or args.fit_dynamic):
        parser.error("--static-params 仅用于 --dynamic 或 --fit-dynamic")
    if not 0 < args.speed <= 1:
        parser.error("--speed 必须在 (0, 1] 内")
    if args.dry_run and (args.fit or args.fit_dynamic or args.export_urdf):
        parser.error("离线拟合与轨迹预览请选择一种")
    args.hopcan_dir = dynamic.dynamic_directory(args.hopcan_dir)
    return args


def main():
    args = parse_args()
    use_dynamic = bool(args.all or args.dynamic or args.fit_dynamic)
    use_static = bool(args.collect or args.all or args.resume or args.fit)
    preview = args.dry_run or not (use_static or use_dynamic)
    try:
        if args.auto_real:
            if not sys.stdin.isatty():
                raise RuntimeError("自动真机辨识须从现场终端启动")
            print(f"真机自动辨识 · {args.channel} · 静态 → 动态 {args.speed:g} 倍训练和验证 → 导出后退出。"
                  "检查通过后自动使能，请全程保持净空并值守急停。", flush=True)
        if args.check_disabled:
            print(f"{args.channel} · 仅检查七轴失能反馈，临时开关主动上报，不使能、不发运动指令、不写零点。",
                  flush=True)
            hottest = check_disabled(args.channel, report=True)
            if hottest >= 60:
                raise RuntimeError(f"最高温度 {hottest:g} °C，未低于 60°C。单次检查结束，不会自动启动。")
            print("本次失能检查通过，已退出。实际采集前仍会复查。")
            return 0
        routes = read_routes()
        model = load_identified_rs_model(load_robot_model(load_cfg("rebotarm_rs.yaml")["urdf_path"]))
        if args.export_urdf:
            source = args.export_urdf.expanduser().resolve()
            fit_data, digest = read_rs_fit(source)
            builtin = source == (DEFAULT_RS_IDENTIFICATION.parent / "rs_static_121.npz").resolve()
            if builtin and digest != STATIC_RS_FITS["static-121"][1]:
                raise ValueError("内置 121 静力学文件校验失败")
            name = "ReBot_Arm_RS_121.urdf" if builtin else urdf_path(source).name
            output = (args.output or ROOT / "calibration" / "rs" / name).expanduser().resolve()
            if output.suffix != ".urdf" or output.exists() or ROOT / "urdf" in output.parents:
                raise ValueError("请用 --output 指定 urdf 目录外的新 .urdf 路径")
            hopcan = None
            if "two_stage" in fit_data:
                dynamic.verify_sources(args.hopcan_dir)
                hopcan = args.hopcan_dir
            output.parent.mkdir(parents=True, exist_ok=True)
            publish(model, source, output, ENV, hopcan=hopcan, expected_digest=digest)
            return 0
        default = "rs/" + dynamic.FUSED_NAME if use_dynamic else "rs_gravity.npz"
        output = (args.output or ROOT / "calibration" / default).expanduser().resolve()
        source = (args.static_params or DEFAULT_RS_IDENTIFICATION.parent / "rs_static_121.npz").expanduser().resolve()
        if use_static or not use_dynamic:
            print("121 姿态（基础 100 + J3 12 + 折叠 9）· 原路线含过渡和补采")
            if preview:
                if args.resume:
                    saved = resume_samples(args.channel, args.resume.expanduser().resolve(), routes)
                    missing = TARGETS - saved.keys()
                    print(f"续采预览 · 已采 {len(saved)}/{len(TARGETS)}，还差 {len(missing)} 个静态目标")
                    for name, rows in routes.items():
                        pending = {int(row["pose_id"]) for row in rows} & missing
                        if pending:
                            print(f"{name} · {len(rows)} 个位置，含 {len(pending)} 个待采目标")
                            missing -= pending
                    print("以上按各批均成功估算，未采齐时按原路线补采。")
                else:
                    for name, rows in routes.items():
                        print(f"{name} · {len(rows)} 个位置")
                print(PLAN)
        if use_dynamic:
            print("动态辨识锁定静态重力 ·", "本轮实测结果" if args.all else source, flush=True)
            if not args.all:
                load_custom_rs_gravity(model, source)
            dynamic.preview(args, model, ENV)
        if preview:
            print(f"离线预览 · 不连接 CAN · 计划输出 {urdf_path(output)}")
            return 0
        if (output.suffix not in (".npz", ".urdf") or output.exists() or urdf_path(output).exists()
                or ROOT / "urdf" in output.parents):
            raise ValueError("请用 --output 指定 urdf 目录外的新 .urdf 或 .npz 文件，不覆盖已有导出")
        output.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        if args.resume:
            work = args.resume.expanduser().resolve()
        else:
            work = ROOT / "logs/rs_gravity_identification" / stamp
            work.mkdir(parents=True)
        print("会话目录", work, flush=True)
        script = str(Path(__file__).resolve())
        if use_static:
            if args.fit:
                pairs = read_pairs(args.fit.expanduser())
            else:
                resume = [sys.executable, script, "--resume", str(work), "--channel", args.channel,
                          "--output", str(output)]
                if args.all:
                    resume.extend(["--all", "--speed", str(args.speed), "--hopcan-dir", str(args.hopcan_dir)])
                if not args.auto_real:
                    print("同机续采命令", shlex.join(resume))
                pairs = collect(args.channel, work, routes, bool(args.resume), auto_real=args.auto_real)
            results = work / ("fit_" + stamp)
            results.mkdir()
            source = results / "rs_gravity.npz" if args.all else output
            fit(pairs, results, source, model)
        if use_dynamic:
            folder = work / ("dynamic_" + stamp)
            folder.mkdir()
            gravity = dynamic.snapshot_gravity(model, source, folder / "rs_gravity.npz",
                                               builtin=not args.all and args.static_params is None)
            if args.fit_dynamic:
                records = [p.expanduser().resolve() for p in args.fit_dynamic]
            else:
                if not args.auto_real:
                    print("复用本轮静态结果的动态采集命令", shlex.join([
                        sys.executable, script, "--dynamic", "--static-params", str(gravity),
                        "--hopcan-dir", str(args.hopcan_dir), "--channel", args.channel,
                        "--speed", str(args.speed), "--output", str(output)]))
                records = dynamic.collect_dynamic(args, folder, run_motion, recheck=wait_until_ready)
            if not args.auto_real:
                print("仅重新拟合（不连接 CAN）", shlex.join([
                    sys.executable, script, "--fit-dynamic", *map(str, records), "--static-params", str(gravity),
                    "--hopcan-dir", str(args.hopcan_dir), "--output", str(output)]), flush=True)
            dynamic.fit_dynamic(args, model, gravity, records, folder, output, ENV)
            if args.auto_real:
                print(f"辨识完成，已停止。模型 {urdf_path(output)}")
        return 0
    except (KeyboardInterrupt, EOFError, OSError, ValueError, TypeError, KeyError, RuntimeError,
            subprocess.CalledProcessError) as exc:
        print(f"未完成 · {exc or '已中断'}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
