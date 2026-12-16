"""Example 13's dynamic stage. All motor commands and fitting stay in Hopcan's scripts."""

from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np

from reBotArm_control_py.dynamics.hopcan_rs import FUSED_NAME, load_fused_rs_model
from reBotArm_control_py.dynamics.static_rs import (
    STATIC_RS_FITS, load_custom_rs_gravity, read_rs_fit,
)

HOPCAN_DIR = Path.home() / "Dynamic-Parameter-Identification"
REVISION = "07385b57ef650f918ce0e9456b5bb5972af559ad"
# Pin the executable sources, robot configuration and exact excitation paths.
FILES = {
    "src/collect_hardware_dynamic.py": "1ab69a2633b8669c11ae3f85765f24cba6a3f5a8a66dc10dc3c9132d864e82ed",
    "src/identify_dynamics.py": "66d80ca9b986543f85c5c1c14f05dd2e6bc3e8df329d8d54b4cd8a56b616a977",
    "src/rebotArm_handle.py": "351c675f4a5f7972215cb613effee0b05b2c90ed0d5f7c98b0667d583f95342a",
    "config/rebotRS.yaml": "b84b5d01ddcdd0f041b0629b39c0e8e91b50cbcea81a0f89e34b8e7dc45fbb1f",
    "reBot-B601-RS_fixend/urdf/ReBot_Arm_RS_sim.urdf":
        "4bb396cd306d48d31f7bf3be0af910e2addc515056c5c2f2ed78ee351839e621",
    "result/generate_traj/rs_train_traj.csv": "217d4e330ceb33dbb9397ce67efceb9368a7904ebea42555e908fc572643dd4e",
    "result/generate_traj/rs_val_traj.csv": "4e63380fc037726d9942285ec613b5eda9da90ec689ece3080261b81f7a6a5d4",
}
SPLITS = ("train", "val")


def verify_sources(source):
    for name, expected in FILES.items():
        path = source / name
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"缺少或不匹配 {path}，请用 --hopcan-dir 指向 Hopcan 动力学仓库 {REVISION}")


def collector(args, split, output):
    return [sys.executable, "src/collect_hardware_dynamic.py", "--model", "rs",
            "--transport", "pcan", "--channel", args.channel, "--split", split,
            "--speed", str(args.speed), "--out", str(output)]


def preview(args, model, env):
    verify_sources(args.hopcan_dir)
    try:
        import scipy.signal  # noqa: F401
        from motorbridge import RID_KP_ASR, RID_KI_ASR, RID_KP_APR, RID_KI_APR  # noqa: F401
    except ImportError as exc:
        raise ValueError(f"动态辨识依赖缺失，请运行 uv sync --extra identification · {exc}") from exc
    if args.fit_dynamic:
        return
    for split in SPLITS:
        plan = np.loadtxt(args.hopcan_dir / f"result/generate_traj/rs_{split}_traj.csv",
                          delimiter=",", skiprows=1)
        q = plan[:, 1:]
        if (not np.isfinite(plan).all() or np.any(np.diff(plan[:, 0]) <= 0)
                or np.any(q < model.lowerPositionLimit) or np.any(q > model.upperPositionLimit)
                or np.max(np.abs(q[[0, -1]])) > 1e-6):
            raise ValueError(f"动态轨迹 {split} 不符合本地 RS 关节范围或起止条件")
        print(f"{split} · J1–J6 指令范围 °", np.round(np.degrees([q.min(0), q.max(0)]), 1), flush=True)
        subprocess.run(collector(args, split, f"{split}.csv") + ["--dry-run"],
                       cwd=args.hopcan_dir, env=env, check=True)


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


def collect_dynamic(args, folder, run_motion):
    print("动态激励将自动运行 train 和 val，两段之间回零失能、复查、自动再使能。")
    print("仅原装空夹爪 RS。复核整段扫掠空间、回程、承托、防坠和线缆，固定底座，清场并全程值守急停。")
    print("原脚本绕过 SDK 温控和运动保护。Ctrl+C 会尝试回零，不能替代急停。")
    if not sys.stdin.isatty() or input("确认动态激励现场就绪，输入 DYNAMIC 开始：").strip() != "DYNAMIC":
        raise RuntimeError("动态采集已取消，已有静态参数保留")
    records = []
    for split in SPLITS:
        verify_sources(args.hopcan_dir)
        batch = folder / split
        batch.mkdir()
        output = batch / f"rs_{split}_real_records.csv"
        run_motion(args.channel, batch, collector(args, split, output), args.hopcan_dir)
        log = (batch / "collector.log").read_text(encoding="utf-8")
        if "收到 Ctrl+C" in log or "[采集完成]" not in log or "finish" not in log.splitlines():
            raise RuntimeError(f"{split} 采集未完整结束，停止后续运动和拟合")
        records.append(output.with_suffix(".npz"))
        trajectory = args.hopcan_dir / f"result/generate_traj/rs_{split}_traj.csv"
        check_records(records[-1], split, np.loadtxt(trajectory, skiprows=1, delimiter=",")[:, 1:])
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
    cmd = [sys.executable, "src/identify_dynamics.py", "--model", "rs", "--mode", "real",
           "--static-params", str(gravity), "--train", str(records[0]), "--val", str(records[1]),
           "--torque-key", "tau", "--vel-mode", "diff", "--trim-edges", "100", "--filter-cutoff", "2.5",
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
    raw = result.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("融合参数在校验后发生变化")
    with output.open("xb") as stream:
        stream.write(raw)
    print(f"已导出 RS 融合参数 {output} · fused-{digest[:12]}")
    print("以下为离线检查命令，去掉 --dry-run 才会连接实机。")
    for script in ("11_rs_hand_guided_damping.py", "12_rs_cartesian_impedance.py"):
        print(shlex.join([sys.executable, str(Path(__file__).with_name(script)), "--params", str(output), "--dry-run"]))
