"""静态回归子：重力（精确）+ 光滑库仑摩擦。"""

import numpy as np
import pinocchio as pin

# 每连杆 10 个动态参数名（与 pinocchio toDynamicParameters 顺序一致）
PARAM_NAMES = ["m", "m*cx", "m*cy", "m*cz",
               "Ixx", "Ixy", "Iyy", "Ixz", "Iyz", "Izz"]

# 重力只依赖前 4 个参数 [m, m·cx, m·cy, m·cz]
N_GRAVITY_PER_BODY = 4


def gravity_params_from_model(model):
    """返回各运动连杆的 4 个重力相关参数 [m, m·cx, m·cy, m·cz]，共 4n 个。

    顺序：body1 的 4 个，body2 的 4 个，…。与 static_regressor 的重力列
    一一对应。
    """
    pi = []
    for j in range(1, model.njoints):
        dyn = np.asarray(model.inertias[j].toDynamicParameters(), dtype=float)
        pi.extend(list(dyn[:N_GRAVITY_PER_BODY]))
    return np.asarray(pi, dtype=float)


def static_regressor(model, data, q, dq, K_coulomb=300.0):
    """单样本静态回归子 Y，形状 (nv, 4n + nv)。

    重力部分：pin.computeJointTorqueRegressor(q, 0, 0) 精确得到（等价于
    参考里的 "RNEA 有限差分"，但免差分），再按每连杆 10 块切出前 4 个
    重力列。
    摩擦部分：光滑库仑摩擦的对角块 diag(tanh(q̇/K))，逐关节独立参数 f_c。

    K_coulomb 控制 tanh 的陡峭度：q̇/K 很小时近似线性 f_c·q̇/K，q̇ 很大时
    饱和到 f_c。辨识摩擦需要非零 q̇；静态数据（q̇≈0）下摩擦列近乎 0。
    """
    nv = model.nv
    q = np.asarray(q, dtype=float)
    dq = np.asarray(dq, dtype=float)
    Yg_full = np.asarray(
        pin.computeJointTorqueRegressor(model, data, q, np.zeros(nv), np.zeros(nv)),
        dtype=float,
    )
    cols = []
    for j in range(model.njoints - 1):
        cols.extend(range(10 * j, 10 * j + N_GRAVITY_PER_BODY))
    Yg = Yg_full[:, cols]                                   # (nv, 4n)
    Yf = np.diag(np.tanh(dq / K_coulomb))                   # (nv, nv)
    return np.hstack([Yg, Yf])


def build_static_Y(model, data, Q, DQ, K_coulomb=300.0):
    """堆叠 N 个样本 → (N*nv, 4n+nv)。"""
    nv = model.nv
    ncol = N_GRAVITY_PER_BODY * (model.njoints - 1) + nv  #nv 是6个关节的摩擦
    Y = np.empty((len(Q) * nv, ncol))
    for i, (q, dq) in enumerate(zip(Q, DQ)):
        Y[i * nv:(i + 1) * nv] = static_regressor(model, data, q, dq, K_coulomb)
    return Y


def approach_sign(Q, fallback=1.0):
    """静态数据的摩擦回归子：每行是该位形的“接近方向” sign(q_k − q_{k−1})。

    静止时 q̇≈0，tanh(q̇/K) 恒为 0，摩擦方向由最后一次运动方向决定。
    返回 (N, nv)；第一行没有前一点，取 fallback。
    """
    Q = np.asarray(Q, dtype=float)
    s = np.sign(np.diff(Q, axis=0))
    s[s == 0.0] = fallback
    return np.vstack([np.full((1, Q.shape[1]), fallback), s])