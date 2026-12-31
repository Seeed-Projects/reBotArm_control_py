"""Example 13's dynamic stage. All motor commands and fitting stay in Hopcan's scripts."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from example.rs_training_plan import FOLD_PAIRS, PLAN_DIGESTS, fit_inputs, inspect_fold, write_plan
from example.rs_urdf_export import publish
from reBotArm_control_py.dynamics.hopcan_rs import FUSED_NAME, load_fused_rs_model
from reBotArm_control_py.dynamics.static_rs import (
    STATIC_RS_FITS, load_custom_rs_gravity, read_rs_fit,
)

DYNAMIC_DIR = "Dynamic-Parameter-Identification"
HOPCAN_DIR = Path.home() / "hopcan-b601" / DYNAMIC_DIR
COLLECTOR_CONFIG = Path(__file__).resolve().parents[1] / "third_party/hopcan_static/config/rebotRS.yaml"
CONFIG_SHA256 = "b84b5d01ddcdd0f041b0629b39c0e8e91b50cbcea81a0f89e34b8e7dc45fbb1f"
REVISION = "ba86a38c1104d2e802e134abe576d7b15b747abb"
# Pin the executable sources, robot configuration and exact excitation paths.
FILES = {
    "src/export_identified_urdf.py": "9a6d7b450edae2171221dd85f3e6853e6a8671951cceb4d915a4ec1f2c66d3fe",
    "src/collect_hardware_dynamic.py": "b309c92d630b20232f6a173e94c0760524b540c8fbbb6cc46fabd006353ac6a6",
    "src/identify_dynamics.py": "66d80ca9b986543f85c5c1c14f05dd2e6bc3e8df329d8d54b4cd8a56b616a977",
    "src/rebotArm_handle.py": "351c675f4a5f7972215cb613effee0b05b2c90ed0d5f7c98b0667d583f95342a",
    "reBot-B601-RS_fixend/urdf/ReBot_Arm_RS_sim.urdf":
        "aa8956b07cabd7755e4fd02c26baa0345ad073012c1c76068bc4893ae3a91563",
    **{f"result/generate_traj/rs_{split}_traj.csv": digest for split, digest in PLAN_DIGESTS.items()},
}
SPLITS = ("train", "val")


class RestCheckFailed(RuntimeError):
    """Fresh disabled feedback failed the stillness check."""


class BatchRestCheckFailed(RestCheckFailed):
    """A collector exited successfully, but its subsequent rest check failed."""


def dynamic_directory(path):
    root = path.expanduser().resolve()
    return root / DYNAMIC_DIR if (root / DYNAMIC_DIR).is_dir() else root


def verify_sources(source, *, collector_dir=None):
    # Hopcan resolves config relative to rebotArm_handle.py. Isolate the two
    # verified scripts with the same MIT gains used by the original example.
    config = COLLECTOR_CONFIG.read_bytes()
    if sha256(config).hexdigest() != CONFIG_SHA256:
        raise ValueError("案例 13 的 RS 采集配置校验失败")
    if collector_dir is not None:
        (collector_dir / "config").mkdir()
        (collector_dir / "src").mkdir()
        (collector_dir / "config/rebotRS.yaml").write_bytes(config)
    for name, expected in FILES.items():
        path = source / name
        raw = path.read_bytes() if path.is_file() else b""
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"缺少或不匹配 {path}，请用 --hopcan-dir 指向 hopcan/Parameter-Identification "
                             f"PR #1 的 {REVISION}，参见 README_zh.md 示例 13")
        if collector_dir is not None and name in ("src/collect_hardware_dynamic.py", "src/rebotArm_handle.py"):
            (collector_dir / name).write_bytes(raw)


def collector(args, split, output, trajectory):
    return [sys.executable, "src/collect_hardware_dynamic.py", "--model", "rs",
            "--transport", "pcan", "--channel", args.channel, "--split", split,
            "--speed", str(args.speed), "--traj", str(trajectory.resolve()), "--out", str(output)]


def preview(args, model, env):
    try:
        import scipy.signal  # noqa: F401
        from motorbridge import RID_KP_ASR, RID_KI_ASR, RID_KP_APR, RID_KI_APR  # noqa: F401
    except ImportError as exc:
        raise ValueError(f"动态辨识依赖缺失，请运行 uv sync --extra identification · {exc}") from exc
    if args.fit_dynamic:
        verify_sources(args.hopcan_dir)
        return
    print("轨迹预览只核对指令，实机跟踪偏差可能改变部件间隙。", flush=True)
    with TemporaryDirectory(prefix="rs-preview-") as tmp:
        verify_sources(args.hopcan_dir, collector_dir=Path(tmp))
        print(f"Hopcan PR #1 · {REVISION[:7]} · 使用案例 13 原有 RS 采集增益", flush=True)
        for split in SPLITS:
            trajectory = Path(tmp) / f"rs_{split}_traj.csv"
            plan = write_plan(args.hopcan_dir, split, trajectory)
            q = plan[:, 1:]
            if (not np.isfinite(plan).all() or np.any(np.diff(plan[:, 0]) <= 0)
                    or np.any(q < model.lowerPositionLimit) or np.any(q > model.upperPositionLimit)
                    or np.max(np.abs(q[[0, -1]])) > 1e-6):
                raise ValueError(f"动态轨迹 {split} 不符合本地 RS 关节范围或起止条件")
            print(f"{split} · J1–J6 指令范围 °", np.round(np.degrees([q.min(0), q.max(0)]), 1), flush=True)
            if getattr(args, "dry_run", False):
                from reBotArm_control_py.actuator import load_cfg
                distance = inspect_fold(q, load_cfg("rebotarm_rs.yaml")["urdf_path"])
                print(f"{split} · 动态指令及插值抽检未发现模型碰撞。历史重叠的 {len(FOLD_PAIRS)} 对网格"
                      f"在指令点的最小间距 {distance*1000.:.1f} mm，仅指夹爪座与连杆。", flush=True)
            subprocess.run(collector(args, split, Path(tmp) / f"{split}.csv", trajectory) + ["--dry-run"],
                           cwd=tmp, env=env, check=True)


def check_records(path, split, expected=None):
    with np.load(path, allow_pickle=False) as rec:
        if (rec["model"].tolist() != "rs" or rec["split"].tolist() != split
                or rec["names"].tolist() != [f"joint{i}" for i in range(1, 7)]):
            raise ValueError(f"需要 RS 实机 {split} 六轴记录 · {path}")
        t = rec["time"]
        if (t.ndim != 1 or t.size <= 200 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)):
            raise ValueError(f"{split} 时间戳异常或样本不足")
        for key in ("qpos", "qvel", "tau", "q_des"):
            a = rec[key]
            if a.shape != (len(t), 6) or not np.isfinite(a).all():
                raise ValueError(f"{split} 的 {key} 数据无效")
        q = rec["q_des"]
        if np.max(np.abs(q[[0, -1]])) > 1e-6 or (expected is not None and not np.array_equal(q, expected)):
            raise ValueError(f"{split} 轨迹未完成或与计划不一致")


def _verified_split(batch, split, expected):
    log = (batch / "collector.log").read_text(encoding="utf-8")
    if "收到 Ctrl+C" in log or "[采集完成]" not in log or "finish" not in log.splitlines():
        raise RuntimeError(f"{split} 采集未完整结束，停止后续运动和拟合")
    record = batch / f"rs_{split}_real_records.npz"
    check_records(record, split, expected)
    return record


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _split_info(args, batch, split, previous):
    """Bind a completed recording to its session, command file and static model."""
    return dict(run=batch.parent.name, channel=args.channel, speed=args.speed,
                gravity=_digest(batch.parent / "rs_gravity.npz"),
                plan=_digest(batch / f"rs_{split}_traj.csv"),
                log=_digest(batch / "collector.log"),
                record=_digest(batch / f"rs_{split}_real_records.npz"),
                train=_digest(previous[0]) if previous else None)


def collect_dynamic(args, folder, run_motion, *, recheck=None):
    print("动态激励将自动运行 train 和 val，两段之间回零失能、复查、自动再使能。")
    print("仅原装空夹爪 RS。复核整段扫掠空间、回程、承托、防坠和线缆，固定底座，清场并全程值守急停。")
    print("原脚本绕过 SDK 温控和运动保护。Ctrl+C 会尝试回零，不能替代急停。")
    automatic = getattr(args, "auto_real", False)
    if not sys.stdin.isatty() or (not automatic and
            input("确认动态激励现场就绪，输入 DYNAMIC 开始：").strip() != "DYNAMIC"):
        raise RuntimeError("动态采集已取消，已有静态参数保留")
    session = folder.parent
    if automatic and (session / "auto_val.json").exists() and not (session / "auto_train.json").exists():
        raise ValueError("已有验证记录但缺少对应训练记录，请核对会话")
    records = []
    for split in SPLITS:
        verify_sources(args.hopcan_dir)
        batch = folder / split
        batch.mkdir()
        output = batch / f"rs_{split}_real_records.csv"
        trajectory = batch / f"rs_{split}_traj.csv"
        plan = write_plan(args.hopcan_dir, split, trajectory)
        checkpoint = session / f"auto_{split}.json"
        if automatic and checkpoint.is_file():
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            info = saved["data"]
            run = info["run"]
            if not run.startswith("dynamic_") or Path(run).name != run:
                raise ValueError("动态记录目录无效")
            original = session / run / split
            if (info != _split_info(args, original, split, records)
                    or info["gravity"] != _digest(folder / "rs_gravity.npz")
                    or info["plan"] != _digest(trajectory)):
                raise ValueError(f"{split} 已保存的参数、路线或记录不一致，未启动")
            record = _verified_split(original, split, plan[:, 1:])
            if saved["postcheck_passed"] is not True:
                if recheck is None:
                    raise RuntimeError("上次批后检查未通过，须复查七轴")
                recheck(args.channel)
            print(f"{split} 已核验，沿用本会话记录，不重复运动。", flush=True)
        else:
            rest_error = None
            try:
                with TemporaryDirectory(prefix="rs-collector-") as tmp:
                    verify_sources(args.hopcan_dir, collector_dir=Path(tmp))
                    run_motion(args.channel, batch, collector(args, split, output, trajectory), Path(tmp))
            except BatchRestCheckFailed as exc:
                if not automatic:
                    raise
                rest_error = exc
            record = _verified_split(batch, split, plan[:, 1:])
            if automatic:
                data = _split_info(args, batch, split, records)
                with checkpoint.open("x", encoding="utf-8") as stream:
                    json.dump(dict(data=data, postcheck_passed=rest_error is None,
                                   reason=str(rest_error) if rest_error else None), stream, ensure_ascii=False)
            if rest_error is not None:
                print(f"{split} 记录已核验并保留，本次停止。", flush=True)
                raise rest_error
        records.append(record)
    return records


def snapshot_gravity(model, source, dest, *, builtin):
    with source.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    if builtin and sha256(raw).hexdigest() != STATIC_RS_FITS["static-121"][1]:
        raise ValueError("内置 121 静力学文件校验失败")
    dest.write_bytes(raw)
    load_custom_rs_gravity(model, dest)
    return dest


def fit_dynamic(args, model, gravity, records, folder, output, env):
    # Always pass both datasets. Upstream defaults include records from a different arm.
    verify_sources(args.hopcan_dir)
    if len(records) != 2 or records[0].samefile(records[1]):
        raise ValueError("需要独立的训练、验证两组实机记录")
    for path, split in zip(records, SPLITS):
        check_records(path, split)
    inputs, preprocessing = fit_inputs(args.hopcan_dir, records, folder)
    cmd = [sys.executable, "src/identify_dynamics.py", "--model", "rs", "--mode", "real",
           "--static-params", str(gravity), "--train", str(inputs[0]), "--val", str(inputs[1]),
           "--torque-key", "tau", *preprocessing,
           "--output-dir", str(folder), "--no-plot"]
    subprocess.run(cmd, cwd=args.hopcan_dir, check=True, env=env)
    report = json.loads((folder / "rs_real_report.json").read_text(encoding="utf-8"))
    diag = report["data_sufficiency"]
    if (not report["physical_feasibility_sdp"] or not report["inertia_spd_check"]["all_spd"]
            or not diag["sufficient"] or diag["rank"] < diag["n_params"]
            or not np.isfinite(report["val_metrics"]["overall"]["rmse_nm"])):
        raise ValueError("动力学数据充分性、正定性或验证集检查未通过，请查看会话报告")
    result = folder / FUSED_NAME
    _, _, digest = load_fused_rs_model(model, result)
    static, _ = read_rs_fit(gravity)
    fused, _ = read_rs_fit(result)
    for field, value in (("idx_g", static["idx_g"]), ("pi_g", static["pi_hat"][:len(static["idx_g"])]),
                         ("offset", static["offset"]), ("has_offset", static["has_offset"])):
        if not np.array_equal(fused["static_" + field], value):
            raise ValueError("融合文件未保留选定的静力学重力参数")
    publish(model, result, output, env, hopcan=args.hopcan_dir, expected_digest=digest)
