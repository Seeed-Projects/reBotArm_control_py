import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from param_id import linalg
from param_id.base_params import select_base_columns
from param_id.data_io import load_mujoco_dataset
from param_id.estimators import irls_huber, ols, robust_wls
from param_id.regressor import build_static_Y, gravity_params_from_model
from param_id.robot_model import build_model

ROOT = Path(__file__).resolve().parent.parent
DYNAMIC_ROOT = ROOT.parent / "Dynamic-Parameter-Identification"

MODELS = {
    "dm": {
        "real_data": ROOT / "results" / "hardware_dm" / "dm_joint_angles.csv",
        "sim_data": ROOT / "results" / "sim_dm" / "dm_static_records.npz",
        "urdf": ROOT / "reBot-B601_DM_fixend" / "urdf" / "reBot-DevArm_fixend.urdf",
        "results_real": ROOT / "results" / "id_dm" / "real",
        "results_sim": ROOT / "results" / "id_dm" / "sim",
    },
    "rs": {
        "real_data": ROOT / "results" / "hardware_rs" / "rs_joint_angles.csv",
        "sim_data": ROOT / "results" / "sim_rs" / "rs_static_records.npz",
        "urdf": ROOT / "reBot-B601-RS_fixend" / "urdf" / "ReBot_Arm_RS_sim.urdf",
        "results_real": ROOT / "results" / "id_rs" / "real",
        "results_sim": ROOT / "results" / "id_rs" / "sim",
    },
}

# 摩擦列 L2 范数低于此值视为未被激励（静态数据 q̇≈0，f_c 不可辨识）
FRICTION_EXCITE_TOL = 1e-5
# 同一姿态两侧落点的允许差 (rad)：与采集端 POS_TOL(0.02) 匹配，
# 两侧各自落在目标 +-POS_TOL，最大差 2*POS_TOL，故取 0.06 留余量。
PAIR_TOL = 0.06


def _save_plot(t, tau, tau_hat, resid, outlier_mask, method, out_dir,
               names=None, prefix=""):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[静态辨识] 跳过绘图（matplotlib 不可用: {exc}）")
        return
    nv = tau.shape[1]
    active = [j for j in range(nv)
              if max(np.abs(tau[:, j]).max(), np.abs(tau_hat[:, j]).max()) > 1e-9]
    skipped = [names[j] if names is not None else f"j{j + 1}"
               for j in range(nv) if j not in active]
    if not active:
        active = list(range(nv))
        skipped = []
    nrow = len(active)
    fig, axes = plt.subplots(nrow, 2, figsize=(12, 2.2 * nrow), sharex=True)
    axes = np.atleast_2d(axes)
    for row, j in enumerate(active):
        label = names[j] if names is not None else f"j{j + 1}"
        ax_t, ax_r = axes[row, 0], axes[row, 1]
        ax_t.plot(t, tau[:, j], color="C0", lw=1.6, label="meas")
        ax_t.plot(t, tau_hat[:, j], color="C1", lw=1.0, ls="--", label="pred")
        if outlier_mask.any():
            ax_t.scatter(t[outlier_mask], tau[outlier_mask, j],
                         c="C3", s=10, zorder=3, label="outlier")
        scale = max(np.abs(tau[:, j]).max(), np.abs(tau_hat[:, j]).max())
        ax_t.set_ylim(-1.05 * scale, 1.05 * scale)
        ax_t.set_ylabel(f"{label}\nτ [N·m]")
        if row == 0:
            ax_t.legend(loc="upper right", fontsize=8)
            title = f"Static ID ({method}) — measured vs predicted"
            if skipped:
                title += f"\n(skipped ≈0: {', '.join(skipped)})"
            ax_t.set_title(title)
            ax_r.set_title("residual")
        ax_r.plot(t, resid[:, j], color="C0", lw=0.8)
        ax_r.set_ylabel("resid")
    axes[-1, 0].set_xlabel("t [s]")
    axes[-1, 1].set_xlabel("t [s]")
    fig.tight_layout()
    fig_path = out_dir / f"{prefix}static_{method}.png"
    fig.savefig(fig_path, dpi=140)
    plt.close(fig)
    print(f"[静态辨识] 已保存图 -> {fig_path}")
    return fig_path


def _sync_real_results_to_dynamic(model_name: str, out_dir: Path, files: list[Path]) -> None:
    """将实机静态辨识结果同步一份到动力学参数辨识目录，方便两阶段辨识直接读取。"""
    if not DYNAMIC_ROOT.is_dir():
        return
    dyn_real_dir = DYNAMIC_ROOT / "result" / "static_id" / f"id_{model_name}" / "real"
    if dyn_real_dir.resolve() == out_dir.resolve():
        return
    dyn_real_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for src in files:
        if src is not None and src.is_file():
            dst = dyn_real_dir / src.name
            shutil.copy2(src, dst)
            copied.append(dst.name)
    if copied:
        print(f"[静态辨识] 已同步实机结果到动力学目录 -> {dyn_real_dir} ({', '.join(copied)})")


def main():
    p = argparse.ArgumentParser(description="静态参数辨识（重力基参数 + 偏置）")
    p.add_argument("--model", choices=list(MODELS), default="dm",
                   help="用哪套默认数据/URDF/输出目录：dm（默认）或 rs")
    p.add_argument("--sim", action="store_true",
                   help="使用 MuJoCo 仿真数据（results/sim_<model>/<model>_static_records.npz）")
    p.add_argument("--data-path", type=str, default=None,
                   help="默认指向 results/hardware_<model>/<model>_joint_angles.csv"
                        "（加 --sim 时指向仿真 static_records.npz）")
    p.add_argument("--method", choices=["ols", "huber", "robust_wls"],
                   default="robust_wls")
    p.add_argument("--k-coulomb", type=float, default=300.0)
    p.add_argument("--urdf", type=str, default=None, help="默认随 --model")
    p.add_argument("--results-dir", type=str, default=None,
                   help="默认自动按实机/仿真存到 results/id_<model>/real 或 results/id_<model>/sim")
    p.add_argument("--no-offset", action="store_true",
                   help="不加每关节常值力矩偏置 b_j（默认是加的）")
    p.add_argument("--no-scale", action="store_true",
                   help="关闭每关节行归一化（j4 这类小力矩关节会被 j2/j3 压制）")
    p.add_argument("--joint-weights", type=str, default="1,1,1,1,1,1",
                   help="每关节额外权重（逗号分隔 6 个数），叠在行归一化上；"
                        "想放大 j4 就把第 4 个数调大，如 1,1,1,3,1,1")
    p.add_argument("--noise-std", type=float, default=0.0,
                   help="污染已加载数据以验证鲁棒性（验证用，默认 0）")
    p.add_argument("--outlier-ratio", type=float, default=0.0)
    p.add_argument("--outlier-scale", type=float, default=50.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = MODELS[args.model]
    data_path = (Path(args.data_path) if args.data_path
                 else (cfg["sim_data"] if args.sim else cfg["real_data"]))
    urdf_path = Path(args.urdf) if args.urdf else cfg["urdf"]

    model, data, names, urdf = build_model(str(urdf_path))
    nv = model.nv
    print(f"[静态辨识] 模型={args.model}, URDF={urdf.name}, "
          f"nv={nv}, 关节={names}")

    ds = load_mujoco_dataset(data_path)
    is_sim = args.sim or str(ds["traj_type"]).startswith("mujoco")
    out_dir = (Path(args.results_dir) if args.results_dir
               else (cfg["results_sim"] if is_sim else cfg["results_real"]))
    q = np.asarray(ds["q"], dtype=float)
    dq = np.asarray(ds["dq"], dtype=float)
    tau = np.asarray(ds["tau"], dtype=float)
    if q.shape[1] != nv or tau.shape[1] != nv:
        raise ValueError(
            f"数据关节数 q={q.shape[1]} / tau={tau.shape[1]} != 模型 nv={nv}")
    t = np.arange(q.shape[0], dtype=float) * float(ds["dt"])
    print(f"[静态辨识] 已加载 {data_path}: 样本={len(t)}, "
          f"traj={ds['traj_type']}")

    # 双向采集：同一姿态从两侧各测一次 → 取平均抵消静摩擦；
    # 同时直接从两侧差估计每关节的静摩擦幅值 f_c_static = |τ₊−τ₋|/2。
    signs = ds.get("friction_sign")
    f_c_static = np.zeros(nv)
    if signs is not None and len(q) % 2 == 0:
        signs = np.asarray(signs, dtype=float)
        pos_ok = np.all(np.abs(q[0::2] - q[1::2]) < PAIR_TOL, axis=1)
        dir_ok = np.all(signs[0::2] == -signs[1::2], axis=1)
        pairs_ok = pos_ok & dir_ok
        n_bad = int((~pairs_ok).sum())
        f_c_static = (np.median(np.abs(0.5 * (tau[0::2] - tau[1::2])), axis=0)
                      if pairs_ok.any() else np.zeros(nv))
        if pairs_ok.all():
            q = 0.5 * (q[0::2] + q[1::2])
            tau = 0.5 * (tau[0::2] + tau[1::2])
            dq = 0.5 * (dq[0::2] + dq[1::2])
            t = 0.5 * (t[0::2] + t[1::2])
            print(f"[静态辨识] 双向数据成对平均（抵消静摩擦）："
                  f"{len(q) * 2} -> {len(q)} 个位姿")
        else:
            print(f"[静态辨识] 警告：{n_bad}/{len(pairs_ok)} 对配不上"
                  f"（位置差>{PAIR_TOL} rad 或方向不一致），"
                  f"本次不做成对平均，重力拟合会带静摩擦偏置！")
        print("[静态辨识] 静摩擦幅值 f_c_static (N·m): "
              + np.array2string(f_c_static, precision=3))

    # 可选：污染已加载数据以验证鲁棒性（纯验证，默认关）
    rng = np.random.default_rng(args.seed)
    outlier_mask = np.zeros(len(t), dtype=bool)
    if args.noise_std > 0.0 or args.outlier_ratio > 0.0:
        if args.noise_std > 0.0:
            tau = tau + rng.normal(0.0, args.noise_std, tau.shape)
        n_out = int(len(t) * args.outlier_ratio)
        if n_out > 0:
            idx = rng.choice(len(t), n_out, replace=False)
            outlier_mask[idx] = True
            for i in idx:
                j = int(rng.integers(0, nv))
                tau[i, j] += rng.choice([-1.0, 1.0]) * args.outlier_scale \
                    * rng.uniform(0.5, 1.5)
        print(f"[静态辨识] 注入 N(0,{args.noise_std:g}) + "
              f"{args.outlier_ratio:g} 离群，验证鲁棒性")

    pi_g_true = gravity_params_from_model(model)
    n_g = pi_g_true.size
    K = args.k_coulomb

    Y = build_static_Y(model, data, q, dq, K_coulomb=K)   # (N*nv, n_g+nv)
    Yg = Y[:, :n_g]
    Yf = Y[:, n_g:]

    # 重力部分：CPQR 选基列（秩 10）
    idx_g, rank_g, diag = select_base_columns(Yg)
    print(f"[静态辨识] 重力列 {n_g} -> 基参数 {len(idx_g)}（有效秩 {rank_g}）")
    print(f"            R 对角（主元序）: {np.array2string(diag[:8], precision=3)}")

    # 摩擦部分：只保留被激励的列（静态数据 q̇≈0 时为空）
    f_norms = np.array([linalg.norm(Yf[:, j]) for j in range(nv)])
    f_excited = f_norms > FRICTION_EXCITE_TOL
    idx_f = np.where(f_excited)[0]
    if f_excited.sum() < nv:
        unexcited = [names[j] for j in range(nv) if not f_excited[j]]
        print(f"[静态辨识] 摩擦: {int(f_excited.sum())}/{nv} 个关节被激励；"
              f"{unexcited} 的 f_c 不可辨识（q̇≈0，静态数据下正常）")

    # 每关节常值力矩偏置 b_j：τ = Y_g·π + b
    use_offset = not args.no_offset
    N = len(q)
    B = (np.tile(np.eye(nv), (N, 1)) if use_offset
         else np.zeros((N * nv, 0)))

    Yb = np.hstack([Y[:, idx_g], Yf[:, idx_f], B]) if (idx_f.size or use_offset) \
        else Y[:, idx_g]
    pi_true_b = np.concatenate([pi_g_true[idx_g],
                                np.zeros(Yb.shape[1] - len(idx_g))])

    tau_flat = tau.reshape(-1)

    # 行归一化：每关节方程除以该关节力矩量程，让小力矩关节（j4）不被压制；
    # 再叠上 --joint-weights 的每关节额外权重（默认全 1，可单独放大 j4）。
    jw = np.asarray([float(x) for x in args.joint_weights.split(",")], dtype=float)
    if jw.size != nv:
        raise SystemExit(
            f"--joint-weights 需要 {nv} 个数（逗号分隔），收到 {jw.size} 个："
            f"{args.joint_weights}")
    S_j = np.maximum(np.ptp(tau, axis=0), 0.2)
    joint_factor = jw if args.no_scale else jw / S_j
    row_scale = np.tile(joint_factor, N)
    if args.no_scale:
        print("[静态辨识] 行归一化：关闭，每关节权重 jw = "
              + np.array2string(jw, precision=2))
    else:
        print("[静态辨识] 行归一化 S_j (N·m): "
              + np.array2string(S_j, precision=2))
        if not np.allclose(jw, 1.0):
            print("[静态辨识] 每关节额外权重 jw = "
                  + np.array2string(jw, precision=2))
    Yb_s = Yb * row_scale[:, None]
    tau_s = tau_flat * row_scale

    if args.method == "ols":
        pi_hat = ols(Yb_s, tau_s)
        info = {}
    elif args.method == "huber":
        pi_hat, w = irls_huber(Yb_s, tau_s)
        info = {"huber_mean_w": float(w.mean())}
    else:
        pi_hat, info = robust_wls(Yb_s, tau_s, nv=nv)

    tau_hat = linalg.matvec(Yb, pi_hat)
    resid = (tau_flat - tau_hat).reshape(-1, nv)
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    rmse_per_joint = np.sqrt(np.mean(resid ** 2, axis=0))
    inlier = ~outlier_mask
    rmse_in = float(np.sqrt(np.mean(resid[inlier] ** 2))) if inlier.any() else rmse

    print(f"[静态辨识] 估计方法={args.method}")
    print(f"            力矩 RMSE（全部）= {rmse:.4f} N·m")
    print(f"            力矩 RMSE（内点）= {rmse_in:.4f} N·m")
    print("            逐关节 RMSE (N·m): "
          + ", ".join(f"{names[j]}={rmse_per_joint[j]:.4f}" for j in range(nv)))
    if args.method == "robust_wls":
        per_j = info.get("n_rejected_per_joint")
        extra = (f"，逐关节 {per_j.tolist()}" if per_j is not None else "")
        print(f"            剔除样本 = {info.get('n_rejected')}/{len(t)}"
              f"（注入离群 {int(outlier_mask.sum())}{extra}）")
    if args.method == "huber":
        print(f"            Huber 平均权重 = {info['huber_mean_w']:.4f}")

    at = len(idx_g)
    if idx_f.size:
        print("[静态辨识] 摩擦 f_c (N·m): "
              + np.array2string(pi_hat[at:at + idx_f.size], precision=3))
        at += idx_f.size
    if use_offset:
        print("[静态辨识] 力矩偏置 b (N·m): "
              + np.array2string(pi_hat[at:at + nv], precision=3))

    # 实测 vs 预测（抽 5 个位形）
    idx_test = np.arange(0, len(q), max(1, len(q) // 5))[:5]
    print("[静态辨识] 实测 vs 预测（‖τ_meas − τ̂‖，越小越好）：")
    for n, i in enumerate(idx_test):
        tau_meas = tau[i]
        tau_hat_i = linalg.matvec(Yb[i * nv:(i + 1) * nv], pi_hat)
        err = float(linalg.norm(tau_meas - tau_hat_i))
        print(f"  姿态 {n}（样本 {i}）: 误差={err:.4f} N·m")

    # 保存
    prefix = f"{args.model}_"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = _save_plot(t, tau, tau_hat.reshape(-1, nv), resid, outlier_mask,
                          args.method, out_dir, names=names, prefix=prefix)

    npz_path = out_dir / f"{prefix}static_{args.method}.npz"
    np.savez(
        npz_path,
        pi_hat=pi_hat,
        pi_true_b=pi_true_b,
        idx_g=idx_g,
        idx_f=idx_f,
        param_mode=np.array("base"),
        f_c_static=f_c_static,
        has_offset=np.array(use_offset),
        offset=(pi_hat[at:at + nv] if use_offset else np.zeros(nv)),
        joint_weights=jw,
        rmse=rmse,
        rmse_in=rmse_in,
        rmse_per_joint=rmse_per_joint,
        joint_names=np.array(names),
        data_source=np.array(ds["traj_type"]),
    )
    print(f"[静态辨识] 已保存 -> {npz_path}")
    if not is_sim:
        _sync_real_results_to_dynamic(args.model, out_dir, [npz_path, fig_path])


if __name__ == "__main__":
    main()