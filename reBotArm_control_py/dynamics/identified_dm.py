"""Feedforward from the two-stage, fixed-gripper B601-DM identification."""

from pathlib import Path

import numpy as np
import pinocchio as pin

from .._resources import ASSETS

_ROOT = ASSETS
DM_PARAMS = _ROOT / "calibration/dm/dm_real_identified_params.npz"
BUNDLED_DM_PARAMS = _ROOT / "urdf/DM/identified" / DM_PARAMS.name
DM_REFERENCE = "ReBot_Arm_DM_fixed_gripper.urdf"


def resolve_dm_params(params=None):
    """Select a complete fit. Never mix a local file with a bundled one."""
    if params is not None:
        return Path(params).expanduser().absolute()
    # A partial installation or dangling link must fail before opening the bus.
    for path in (DM_PARAMS, DM_PARAMS.with_name(DM_REFERENCE)):
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        return DM_PARAMS
    return BUNDLED_DM_PARAMS


def load_dm_guidance_model(control_model, params=None):
    """Return a six-axis inertia model and its separately fitted gravity function."""
    params = resolve_dm_params(params)
    reference = params.with_name(DM_REFERENCE)
    if not params.is_file():
        raise FileNotFoundError(params)
    if not reference.is_file():
        raise FileNotFoundError(reference)
    source = pin.buildModelFromUrdf(str(reference))
    names = [f"joint{i}" for i in range(1, 7)]
    if list(source.names)[1:] != names or list(control_model.names)[1:7] != names:
        raise ValueError("DM identification requires the six-axis DM joint order")
    for m in (source, control_model):
        if not m.existFrame("end_link"):
            raise ValueError("DM identification requires end_link")
    sd, cd = source.createData(), control_model.createData()
    for m, d in ((source, sd), (control_model, cd)):
        pin.computeJointJacobians(m, d, pin.neutral(m))
    for i, name in enumerate(names, 1):
        if (source.parents[i] != control_model.parents[i]
                or not sd.oMi[i].isApprox(cd.oMi[i], 1e-9)
                or not np.allclose(pin.getJointJacobian(source, sd, i, pin.LOCAL),
                                   pin.getJointJacobian(control_model, cd, i, pin.LOCAL)[:, :6],
                                   rtol=0, atol=1e-9)):
            raise ValueError(f"DM identification frame or axis mismatch at {name}")
    tool = source.frames[source.getFrameId("end_link")]
    local_tool = control_model.frames[control_model.getFrameId("end_link")]
    if tool.parentJoint != local_tool.parentJoint or not tool.placement.isApprox(local_tool.placement, 1e-9):
        raise ValueError("DM identification tool frame mismatch")

    with np.load(params, allow_pickle=False) as f:
        if (f["model"].item() != "dm" or f["mode"].item() != "real"
                or not f["two_stage"].item() or not f["dynamic_only_regressor"].item()):
            raise ValueError("Expected the two-stage real DM identification")
        idx = f["static_idx_g"]
        coefficients = f["static_pi_g"]
        offset = f["static_offset"] if f["static_has_offset"].item() else np.zeros(6)
        inertias = f["pi_phys"]
        if (idx.ndim != 1 or not idx.size or idx.dtype.kind not in "iu"
                or np.unique(idx).size != idx.size or np.any(idx < 0) or np.any(idx >= 24)
                or coefficients.shape != idx.shape or offset.shape != (6,)
                or inertias.shape != (60,) or not all(np.isfinite(a).all()
                for a in (coefficients, offset, inertias))):
            raise ValueError("Invalid DM identification parameters")
        # Static regression uses [m, mx, my, mz] per link; Pinocchio uses 10 columns per link.
        columns = (idx // 4) * 10 + idx % 4
    # Derive both arm models from the configured URDF. Gripper geometry
    # stays articulated on control_model; only the six-axis fit locks it.
    extra_joints = list(range(len(names) + 1, control_model.njoints))
    static_model = (pin.buildReducedModel(control_model, extra_joints, pin.neutral(control_model))
                         if extra_joints else control_model.copy())
    static_data = static_model.createData()
    dynamic_model = static_model.copy()
    for i, block in enumerate(inertias.reshape(6, 10), 1):
        if block[0] <= 0:
            raise ValueError(f"Invalid identified mass at joint{i}")
        inertia = pin.Inertia.FromDynamicParameters(block)
        moments = np.linalg.eigvalsh(inertia.inertia)
        if moments[0] <= 0 or moments[2] > moments[0] + moments[1] + 1e-10:
            raise ValueError(f"Invalid identified inertia at joint{i}")
        dynamic_model.inertias[i] = inertia
    # Gravity is supplied exclusively by the independent static fit (including its fitted offset).
    dynamic_model.gravity = pin.Motion.Zero()
    zero = np.zeros(6)

    def gravity(q):
        q = np.asarray(q, dtype=float)
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            raise ValueError("Expected six finite DM joint coordinates")
        Y = pin.computeJointTorqueRegressor(static_model, static_data, q, zero, zero)
        return Y[:, columns] @ coefficients + offset

    return dynamic_model, gravity
