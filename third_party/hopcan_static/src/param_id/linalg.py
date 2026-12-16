"""纯 numpy 线性代数助手（无 LAPACK/BLAS）。

所有矩阵-向量乘走 einsum（纯 C 实现，不触发 BLAS），QR 用手写 Householder，
范数用手写 sqrt(sum(x**2))。禁止在此包中使用 np.linalg.*。
"""

import numpy as np


def norm(x):
    """向量 2-范数，用 einsum/sum 避开 BLAS。"""
    return np.sqrt(float((x * x).sum()))


def matvec(M, x):
    """M @ x，einsum 实现（gemv 在长向量时段错误，故不用 np.dot）。"""
    return np.einsum("ij,j->i", M, x)


def vecmat(x, M):
    """x @ M，einsum 实现。"""
    return np.einsum("j,jk->k", x, M)


def back_substitute(R, b):
    """上三角回代求解 R θ = b；对角线过小处置 0（秩亏损分量）。"""
    n = R.shape[0]
    x = np.zeros(n)
    tol = 1e-9 * np.abs(np.diag(R)).max()
    for i in range(n - 1, -1, -1):
        if abs(R[i, i]) <= tol:
            x[i] = 0.0
        else:
            x[i] = (b[i] - (R[i, i + 1:] * x[i + 1:]).sum()) / R[i, i]
    return x


def householder_qr_solve(A, b):
    """QR 最小二乘，只把 Householder 反射作用到右端 b，不显式构造 Q。

    样本数可达数千，构造 m×m 的 Q 要几百 MB；这里每步只更新 R (m×n)
    和 b (m)，内存 O(mn)。秩亏损列由 back_substitute 置 0。
    """
    R = A.astype(float).copy()
    bb = b.astype(float).copy()
    _, n = R.shape
    for k in range(n):
        x = R[k:, k]
        s = norm(x)
        if s < 1e-30:
            continue
        alpha = -np.sign(x[0] if x[0] != 0 else 1.0) * s
        v = x.copy()
        v[0] -= alpha
        vn = norm(v)
        if vn < 1e-30:
            continue
        v = v / vn
        R[k:, k:] -= 2.0 * np.outer(v, vecmat(v, R[k:, k:]))
        bb[k:] -= 2.0 * float(np.einsum("i,i->", v, bb[k:])) * v
    return back_substitute(R[:n, :n], bb[:n])


def cpqr(A):
    """列主元 Householder QR（秩揭示），纯 numpy/无 LAPACK。

    返回 (R, piv, rank, diag)：piv 给出列重排顺序，前 rank 列为线性无关的
    "基参数"列；diag 为 R 对角线绝对值。每步选剩余列中范数最大者作主元，
    因此近零对角线可靠地对应线性相关列。
    """
    m, n = A.shape
    R = A.astype(float).copy()
    piv = list(range(n))
    colnorms = np.array([norm(R[:, j]) for j in range(n)])
    maxnorm = colnorms.max() if n else 1.0
    for k in range(min(m, n)):
        jj = k + int(np.argmax(colnorms[k:]))
        if colnorms[jj] <= 1e-9 * maxnorm:
            break
        if jj != k:
            R[:, [k, jj]] = R[:, [jj, k]]
            piv[k], piv[jj] = piv[jj], piv[k]
            colnorms[k], colnorms[jj] = colnorms[jj], colnorms[k]
        x = R[k:, k]
        s = norm(x)
        alpha = -np.sign(x[0] if x[0] != 0 else 1.0) * s
        v = x.copy()
        v[0] -= alpha
        vn = norm(v)
        if vn < 1e-30:
            continue
        v = v / vn
        R[k:, k:] -= 2.0 * np.outer(v, vecmat(v, R[k:, k:]))
        # 更新剩余列范数（已投影掉前 k+1 维）
        for j in range(k + 1, n):
            colnorms[j] = norm(R[k + 1:, j]) if k + 1 < m else 0.0
        colnorms[k] = abs(alpha)
    diag = np.abs(np.diag(R))
    rank = int((diag > 1e-9 * (diag.max() if diag.size else 1.0)).sum())
    return R, piv, rank, diag


def solve_wls(Y, tau, w, theta0=None, lam=0.0):
    """加权最小二乘：min Σ_i w_i (Y_i θ − τ_i)² + λ²‖θ−θ0‖²。

    w 为每行权重（≥0，通常 = 测量噪声权重 × 鲁棒权重）。
    λ>0 时增广系统满列秩，给出唯一稳定解（IRLS 每次迭代同一参数化）；
    λ=0 时直接 Householder 求解，秩亏损分量由 back_substitute 置 0。
    """
    sw = np.sqrt(np.maximum(np.asarray(w, dtype=float), 0.0))
    Yw = Y * sw[:, None]          # 逐行缩放，纯元素运算不走 BLAS
    tw = tau * sw
    if lam > 0.0:
        n = Y.shape[1]
        Ya = np.vstack([Yw, lam * np.eye(n)])
        ba = np.concatenate([tw, lam * (theta0 if theta0 is not None else np.zeros(n))])
        return householder_qr_solve(Ya, ba)
    return householder_qr_solve(Yw, tw)