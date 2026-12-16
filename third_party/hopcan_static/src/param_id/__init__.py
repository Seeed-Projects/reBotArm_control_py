"""刚体参数辨识包：回归子 / 基参数 / 估计器 / 数据 IO（无 LAPACK/BLAS）。

本环境 numpy 因 C 盘满导致 LAPACK 延迟加载 DLL 失败、gemv 在长向量时
段错误，因此所有矩阵-向量乘走 einsum，QR 用手写 Householder。禁止在本包
中使用 np.linalg.* 以及对大数组的 @ / np.dot。
"""