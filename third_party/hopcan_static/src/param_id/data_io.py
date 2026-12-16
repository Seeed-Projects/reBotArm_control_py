"""从 MuJoCo 采集的 CSV/NPZ 读取辨识数据。"""

import csv
from pathlib import Path

import numpy as np

N_JOINTS = 6


def _read_csv(path):
    """按表头自动识别列名，兼容两类 CSV：

    MuJoCo 采集：time / q_jointN / qd_jointN / tau_bias_jointN（或 tau_rb_）
    实机采集  ：timestamp / jointN / t_jointN（可能没有速度列，按 0 处理）
    """
    with open(path, encoding="utf-8", newline="") as f:
        rows = [row for row in csv.reader(f) if row]
    if len(rows) < 2:
        raise ValueError(
            f"{path} 只有表头、没有数据行（共 {len(rows)} 行）。"
            f"请先采集数据再辨识。")
    header = rows[0]
    data = np.array([[float(x) for x in r] for r in rows[1:]], dtype=float)
    if data.ndim != 2:                      # 只有 1 行数据时会退化成 1 维
        data = data.reshape(len(rows) - 1, -1)

    def pick(*names):
        for name in names:
            if name in header:
                return header.index(name)
        return None

    def columns(*templates):
        """按候选模板依次找 6 个关节的列；任一关节缺失则返回 None。"""
        idx = [pick(*(t.format(k=k) for t in templates))
               for k in range(1, N_JOINTS + 1)]
        return None if any(i is None for i in idx) else idx

    # 时间列：优先按名字找，找不到就用第一列
    t_idx = pick("timestamp", "time")
    time = data[:, t_idx if t_idx is not None else 0]

    # 位置：MuJoCo 用 q_jointN，实机用 jointN
    q_idx = columns("q_joint{k}", "joint{k}")
    if q_idx is None:
        raise KeyError(f"找不到关节位置列（q_jointN / jointN）；header={header}")
    q = data[:, q_idx]

    # 速度：实机数据通常没有这一列，填 0 即可（静态辨识用不到）
    dq_idx = columns("qd_joint{k}", "vel_joint{k}", "dq_joint{k}")
    dq = data[:, dq_idx] if dq_idx is not None else np.zeros_like(q)

    # 力矩：tau_bias（静态）/ tau_rb（动态）/ t_joint（实机）
    tau_idx = columns("tau_bias_joint{k}", "tau_rb_joint{k}", "t_joint{k}")
    if tau_idx is None:
        raise KeyError(
            f"找不到力矩列（tau_bias_jointN / tau_rb_jointN / t_jointN）；"
            f"header={header}")
    # 摩擦方向：双向采集时由采集脚本写入；没有就返回 None（由识别端自行估计）
    dir_idx = columns("dir_joint{k}", "sgn_joint{k}")
    friction_sign = data[:, dir_idx] if dir_idx is not None else None

    if "tau_bias_joint1" in header:
        traj = "mujoco_static"
    elif "tau_rb_joint1" in header:
        traj = "mujoco_dynamic"
    else:
        traj = "hardware_static"

    names = [f"joint{k}" for k in range(1, N_JOINTS + 1)]
    return q, dq, data[:, tau_idx], time, names, traj, friction_sign


def _estimate_dt(time):
    if len(time) < 2:
        return 0.0
    d = np.diff(time)
    d = d[d > 0]
    return float(np.median(d)) if d.size else 0.0


def load_mujoco_dataset(path):
    """读取采集数据 → dict{q, dq, tau, dt, traj_type, names}。

    .npz 读键 qpos/qvel/tau_bias|tau_rb/time/names；
    否则按 CSV 表头自动识别（兼容 MuJoCo 采集和实机采集两种列名）。
    测量力矩 tau 默认取 tau_bias（纯重力）；dt 由时间列差分中位估计。
    """
    path = Path(path)
    if path.suffix == ".npz":
        d = np.load(path)
        q = np.asarray(d["qpos"], dtype=float)
        dq = np.asarray(d["qvel"], dtype=float)
        if "tau_bias" in d:
            tau = np.asarray(d["tau_bias"], dtype=float)
            traj = "mujoco_static"
        elif "tau_rb" in d:
            tau = np.asarray(d["tau_rb"], dtype=float)
            traj = "mujoco_dynamic"
        else:
            raise KeyError("NPZ 缺少 tau_bias 或 tau_rb")
        if "source" in d:
            traj = str(d["source"])
        time = np.asarray(d["time"], dtype=float)
        names = [str(n) for n in d["names"]] if "names" in d else [
            f"joint{k}" for k in range(1, N_JOINTS + 1)]
        friction_sign = (np.asarray(d["friction_sign"], dtype=float)
                         if "friction_sign" in d else None)
    else:
        q, dq, tau, time, names, traj, friction_sign = _read_csv(path)
    dt = _estimate_dt(time)
    return {"q": q, "dq": dq, "tau": tau, "dt": dt,
            "traj_type": traj, "names": names,
            "friction_sign": friction_sign}