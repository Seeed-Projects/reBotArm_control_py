"""估计器：OLS / Huber-IRLS / robust-WLS（Tukey）。全部走 linalg，无 LAPACK。"""

import numpy as np

from . import linalg


def ols(Y, tau):
    """普通最小二乘（Householder QR，秩亏损分量置 0）。"""
    return linalg.householder_qr_solve(Y, tau)


def irls_huber(Y, tau, delta=1.345, n_iter=50, tol=1e-8):
    """迭代重加权最小二乘，Huber 权重 min(1, δ·σ̂/|r|)，σ̂ 用 MAD 估计。

    返回 (theta, w)，w 为最终权重（m 维，离群样本 < 1）。
    """
    m = Y.shape[0]
    w = np.ones(m)
    theta = np.zeros(Y.shape[1])
    for _ in range(n_iter):
        theta_new = linalg.solve_wls(Y, tau, w)
        r = linalg.matvec(Y, theta_new) - tau
        med = float(np.median(r))
        sigma = 1.4826 * float(np.median(np.abs(r - med))) + 1e-12
        a = np.abs(r - med)
        thr = delta * sigma
        w_new = np.where(a <= thr, 1.0, thr / np.maximum(a, 1e-30))
        change = linalg.norm(theta_new - theta) / max(linalg.norm(theta), 1e-12)
        theta, w = theta_new, w_new
        if change < tol:
            break
    return theta, w


def robust_wls(Y, tau, nv, c=4.685, n_iter=50, tol=1e-8):
    """Tukey 双权重 IRLS（再下降型，逐关节估计尺度，大残差完全拒绝）。

    返回 (theta, info)，info = {"n_rejected": 至少一个关节权重≈0 的样本数,
    "n_rejected_per_joint": 每关节被拒绝样本数 (nv,), "iters": 迭代次数}。
    c=4.685 对应 95% 高斯效率。
    """
    m = Y.shape[0]
    n_row = (m // nv) * nv
    w = np.ones(m)
    theta = np.zeros(Y.shape[1])
    iters = 0
    for iters in range(1, n_iter + 1):
        theta_new = linalg.solve_wls(Y, tau, w)
        r = linalg.matvec(Y, theta_new) - tau
        w_new = np.ones(m)
        if n_row > 0:
            r_data = r[:n_row].reshape(-1, nv)
            # 逐关节独立估计中位数和 MAD 尺度，避免低力矩/零重力关节
            # （如 j1/j6）归一化后的噪声被其他关节的紧尺度误杀
            med = np.median(r_data, axis=0)
            sigma = 1.4826 * np.median(np.abs(r_data - med), axis=0) + 1e-12
            a = np.abs(r_data - med) / (c * sigma)
            w_data = np.where(a < 1.0, (1.0 - a * a) ** 2, 0.0)
            w_new[:n_row] = w_data.reshape(-1)
        change = linalg.norm(theta_new - theta) / max(linalg.norm(theta), 1e-12)
        theta, w = theta_new, w_new
        if change < tol:
            break
    # 可能附加了先验行（不一定是 nv 的整数倍），只统计数据行
    wmap = w[:n_row].reshape(-1, nv) if n_row > 0 else np.empty((0, nv))
    # 一条样本被判定为异常 = 其 nv 个方程里至少一个被完全拒绝（Tukey 权重≈0）
    rej_mask = wmap < 1e-6
    n_rejected = int(rej_mask.any(axis=1).sum())
    n_rejected_per_joint = rej_mask.sum(axis=0).astype(int)
    return theta, {
        "n_rejected": n_rejected,
        "n_rejected_per_joint": n_rejected_per_joint,
        "iters": iters,
    }