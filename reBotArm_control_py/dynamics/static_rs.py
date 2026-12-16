"""Static gravity fits for the six-axis B601-RS with the empty fixed gripper."""

from hashlib import sha256
from io import BytesIO

import numpy as np
import pinocchio as pin

from .identified_rs import DEFAULT_RS_IDENTIFICATION


# The 121-pose fit adds nine folded poses to the original 112. Each fit
# uses its own gravity columns and bias, including the offset-free refit.
STATIC_RS_FITS = {
    "static": ("rs_static_112.npz", "281fde8058a44fdc372d7e83c61fe5169e7afb56bb3a28f9d30daf06bb8b4562"),
    "static-121": ("rs_static_121.npz", "7b758890fd84f6d4ee94ba0dd625515f42e30f3d022c19b0e2ef71c5d92d1b07"),
    "static-no-offset": ("rs_static_112_no_offset.npz", "9490adedbcf3aeb010378b713899379c4be3e1b3e9c6991980b8bac993db090b"),
}


def load_rs_static_gravity(model: pin.Model, variant: str = "static"):
    """Bind one calibrated regressor to an RS model from load_identified_rs_model.

    Allocate separate Pinocchio scratch space once per session. The original
    model's inertias and armature remain available for effective-mass damping.
    """
    filename, digest = STATIC_RS_FITS[variant]
    raw = (DEFAULT_RS_IDENTIFICATION.parent / filename).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"RS 静态辨识参数校验失败：{filename}")
    with np.load(BytesIO(raw), allow_pickle=False) as fit:
        if model.nq != 6 or model.nv != 6 or list(model.names)[1:] != fit["joint_names"].tolist():
            raise ValueError("RS 静态辨识需要匹配的六轴关节模型")
        # hopcan selects base columns from [mass, hx, hy, hz] per moving
        # body. Pinocchio stores these as the first four of ten columns.
        indices = fit["idx_g"]
        columns = 10 * (indices // 4) + indices % 4
        weights = fit["pi_hat"][:len(indices)]
        bias = fit["offset"]  # already zero for the independently refitted model

    data = model.createData()
    zero = np.zeros(6)

    def gravity(q):
        regressor = pin.computeJointTorqueRegressor(model, data, q, zero, zero)
        return regressor[:, columns] @ weights + bias

    return gravity
