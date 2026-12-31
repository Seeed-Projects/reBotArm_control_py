"""Static gravity fits for the six-axis B601-RS with the empty fixed gripper."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pinocchio as pin

from .identified_rs import DEFAULT_RS_IDENTIFICATION
from .legacy_rs import regression_model


# The 121-pose fit adds nine folded poses to the original 112. Each fit
# uses its own gravity columns and bias, including the offset-free refit.
STATIC_RS_FITS = {
    "static": ("rs_static_112.npz", "281fde8058a44fdc372d7e83c61fe5169e7afb56bb3a28f9d30daf06bb8b4562"),
    "static-121": ("rs_static_121.npz", "7b758890fd84f6d4ee94ba0dd625515f42e30f3d022c19b0e2ef71c5d92d1b07"),
    "static-no-offset": ("rs_static_112_no_offset.npz", "9490adedbcf3aeb010378b713899379c4be3e1b3e9c6991980b8bac993db090b"),
}


def _builtin(variant):
    filename, digest = STATIC_RS_FITS[variant]
    raw = (DEFAULT_RS_IDENTIFICATION.parent / filename).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"RS 静态辨识参数校验失败：{filename}")
    return raw


# With the STEP wrist's exact quarter turns, the gravity columns for
# (link4 hy, link5 hz) and (link5 hx, link6 hz) are interchangeable.
# Hopcan uses pivoted QR, so a new recording can pick either member.
LEGACY_COLUMNS = (5, 6, 9, 10, 13, 14, 17, 18, 21, 22)
RS_BASES = {tuple(sorted((5, 6, 9, 10, 13, a, b, 18, 21, 22)))
            for a in (14, 19) for b in (17, 23)}


def step_gravity(indices, fit=None):
    """Resolve static frames independently of the dynamic model revision."""
    columns = tuple(sorted(indices.tolist()))
    if columns not in RS_BASES:
        raise ValueError("RS 重力回归列不匹配")
    if fit is not None and "static_frame" in fit:
        if fit["static_frame"].tolist() != "step":
            raise ValueError("RS 静态辨识坐标系无效")
        return True
    if columns != LEGACY_COLUMNS:
        return True
    if fit is not None and "pi_true_b" in fit:
        # A raw static NPZ includes the unfitted CAD first moments. Use them
        # to disambiguate an identical set of pivots before validating the fit.
        return not np.allclose(fit["pi_true_b"][:10][np.argsort(indices)],
                               _legacy_nominal(), atol=1e-10, rtol=1e-7)
    return False  # Historical fused files and XML have no CAD metadata.


def _legacy_nominal():
    with np.load(BytesIO(_builtin("static-121")), allow_pickle=False) as reference:
        return reference["pi_true_b"][:10][np.argsort(reference["idx_g"])]


def _bind(model, fit):
    if model.nq != 6 or model.nv != 6 or list(model.names)[1:] != fit["joint_names"].tolist():
        raise ValueError("RS 静态辨识需要匹配的六轴关节模型")
    # Hopcan uses [mass, hx, hy, hz] per body, Pinocchio uses ten columns.
    indices = fit["idx_g"].astype(np.intp)
    columns = 10 * (indices // 4) + indices % 4
    weights = fit["pi_hat"][:len(indices)]
    bias = fit["offset"]  # The tail of pi_hat must not be added a second time.
    if not step_gravity(indices, fit):
        model = regression_model(model)
    data = model.createData()
    zero = np.zeros(6)

    def gravity(q):
        regressor = pin.computeJointTorqueRegressor(model, data, q, zero, zero)
        return regressor[:, columns] @ weights + bias

    return gravity


def load_rs_static_gravity(model: pin.Model, variant: str = "static"):
    """Bind a checksum-verified built-in fit without changing the inertia model."""
    with np.load(BytesIO(_builtin(variant)), allow_pickle=False) as fit:
        return _bind(model, fit)


def _validate_custom(fit):
    if (fit["param_mode"].tolist() != "base" or fit["data_source"].tolist() != "hardware_static"
            or fit["idx_f"].shape != (0,)):
        raise ValueError("需要 Hopcan 实机静态重力参数，不接受仿真或带摩擦回归列的结果")
    indices = fit["idx_g"]
    if indices.dtype.kind not in "iu" or indices.shape != (10,):
        raise ValueError("RS 重力基列必须完整、唯一并匹配六轴模型")
    has_offset = fit["has_offset"].tolist()
    if not isinstance(has_offset, bool):
        raise ValueError("偏置标志无效")
    n = len(indices) + (6 if has_offset else 0)
    for key, size in (("pi_hat", n), ("pi_true_b", n), ("offset", 6)):
        values = fit[key]
        if values.shape != (size,) or values.dtype.kind != "f" or not np.isfinite(values).all():
            raise ValueError(f"{key} 长度、类型或数值无效")
    if step_gravity(indices, fit):
        # Use the SDK's nominal closed-gripper CAD for the new fit, never
        # the calibrated inertia model passed to the runtime gravity function.
        from ..actuator import load_cfg
        from ..kinematics import load_robot_model

        native = load_robot_model(load_cfg("rebotarm_rs.yaml")["urdf_path"])
        closed = pin.buildReducedModel(native, [7, 8], pin.neutral(native))
        nominal = np.concatenate([link.toDynamicParameters()[:4] for link in closed.inertias[1:]])[np.sort(indices)]
    else:
        nominal = _legacy_nominal()
    if not np.allclose(fit["pi_true_b"][:10][np.argsort(indices)], nominal, atol=1e-10, rtol=1e-7):
        raise ValueError("固定夹爪 RS 辨识模型不匹配，请检查是否误用了 DM 参数")
    if not np.array_equal(fit["offset"], fit["pi_hat"][len(indices):] if has_offset else np.zeros(6)):
        raise ValueError("静态偏置与拟合系数不一致")


def read_rs_fit(path):
    """Load one small numeric Hopcan fit. Never follow paths embedded in the archive."""
    path = Path(path).expanduser()
    if not path.is_file() or path.suffix.lower() != ".npz":
        raise ValueError(f"找不到辨识 NPZ 文件：{path}")
    # Hopcan's numeric fits are only a few KiB. Bound both packed and unpacked size.
    with path.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    try:
        with ZipFile(BytesIO(raw)) as archive:
            if (len(raw) > 1024 * 1024 or sum(e.file_size for e in archive.infolist()) > 1024 * 1024
                    or len(set(archive.namelist())) != len(archive.namelist())):
                raise ValueError("参数包过大或含重复字段")
        with np.load(BytesIO(raw), allow_pickle=False) as fit:
            return dict(fit), sha256(raw).hexdigest()
    except (BadZipFile, EOFError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise ValueError(f"无法使用 {path}：{exc}") from exc


def bind_rs_gravity(model, fit):
    gravity = _bind(model, fit)
    zero_tau = gravity(np.zeros(6))
    if (not np.all(np.isfinite(zero_tau) & (np.abs(zero_tau) <= model.effortLimit))
            or zero_tau[2] <= 0 or zero_tau[3] <= 0):
        raise ValueError("RS 零位补偿力矩超限或 J3/J4 方向不符")
    return gravity


def load_custom_rs_gravity(model: pin.Model, path):
    """Return the validated gravity function and SHA-256 of the same NPZ bytes."""
    fit, digest = read_rs_fit(path)
    try:
        _validate_custom(fit)
        return bind_rs_gravity(model, fit), digest
    except (KeyError, ValueError) as exc:
        raise ValueError(f"无法使用 {path}：{exc}") from exc
