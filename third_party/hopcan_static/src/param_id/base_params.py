"""CPQR 基参数列选择。"""

import numpy as np

from . import linalg


def select_base_columns(Yg):
    """对重力回归子做 CPQR，返回 (idx_g, rank, diag)。

    idx_g：基参数列的下标（原始列序，按主元顺序排列），Y[:, idx_g] 满列秩
    且张成 Yg 的列空间；rank 为有效秩；diag 为 R 对角线（主元序，近零项
    对应可线性组合掉的列 = 零空间）。

    注意：基参数是物理参数的线性组合，不等于某个单独的 m / m·cx 等。
    """
    R, piv, rank, diag = linalg.cpqr(Yg)
    idx_g = np.asarray(piv[:rank], dtype=int)
    return idx_g, rank, diag