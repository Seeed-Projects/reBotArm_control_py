"""Load Hopcan's two-stage RS export without conflating inertia and gravity."""

from pathlib import Path

import numpy as np
import pinocchio as pin

from .static_rs import bind_rs_gravity, read_rs_fit, step_gravity
from .legacy_rs import regression_model

FUSED_NAME = "rs_real_identified_params.npz"


def _numeric(fit, name, size, kinds="f"):
    a = fit[name]
    if a.shape != (size,) or a.dtype.kind not in kinds or not np.isfinite(a).all():
        raise ValueError(f"融合参数 {name} 的维度、类型或数值无效")
    return a


def load_fused_rs_model(model, path):
    """Return a copy of the checked RS kinematics with Hopcan inertia, plus g_static."""
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / FUSED_NAME
    fit, digest = read_rs_fit(path)
    model, gravity = bind_fused_rs_model(model, fit)
    return model, gravity, digest


def embedded_gravity(fit):
    """Validate the gravity component shared by Hopcan and extended URDF files."""
    idx = _numeric(fit, "static_idx_g", 10, "iu")
    current = step_gravity(idx, fit)
    offset = _numeric(fit, "static_offset", 6)
    flag = fit["static_has_offset"].tolist()
    if not isinstance(flag, bool) or (not flag and np.any(offset)):
        raise ValueError("融合参数中的静态偏置标志不一致")
    static = dict(joint_names=np.array([f"joint{i}" for i in range(1, 7)]),
                  idx_g=idx, pi_hat=_numeric(fit, "static_pi_g", 10), offset=offset)
    if current:
        static["static_frame"] = np.array("step")
    return static


def bind_fused_rs_model(model, fit):
    return bind_fused_rs_export(model, fit)[:2]


def bind_fused_rs_export(model, fit):
    """Return the calibrated model, gravity function and dynamic frame revision."""
    try:
        if (fit["model"].tolist() != "rs" or fit["mode"].tolist() != "real"
                or fit["two_stage"].tolist() is not True
                or fit["dynamic_only_regressor"].tolist() is not True):
            raise ValueError("需要 Hopcan RS 实机两阶段动力学参数")
        static = embedded_gravity(fit)
        pi = _numeric(fit, "pi_phys", 60)
        cols = _numeric(fit, "base_cols", 36, "iu")
        beta = _numeric(fit, "beta_inertial", 36)
        if np.max(cols) >= 60 or np.min(cols) < 0 or len(np.unique(cols)) != 36:
            raise ValueError("动力学基列无效")
    except KeyError as exc:
        raise ValueError(f"融合参数缺少 {exc}，静力学单独加载请用 --gravity-npz") from exc

    if model.nq != 6 or model.nv != 6:
        raise ValueError("需要六轴固定夹爪 RS 模型")
    model = model.copy()
    # Hopcan's regressor fits the entire measured inertia. Do not add the
    # unrelated rotor inertia from the default YAML to that fit.
    model.armature = np.zeros(6)
    for j, params in enumerate(pi.reshape(6, 10), 1):
        if params[0] <= 0:
            raise ValueError(f"J{j} 质量无效")
        inertia = pin.Inertia.FromDynamicParameters(params.astype(float))
        moments = np.linalg.eigvalsh(inertia.inertia)
        if (not np.isfinite(moments).all() or moments[0] <= 0
                or moments[2] > moments[0] + moments[1] + 1e-12):
            raise ValueError(f"J{j} 惯量不满足物理约束")
        model.inertias[j] = inertia

    # Check the dynamic basis independently of the locked static fit.
    def matches(frames):
        data = frames.createData()
        rng = np.random.default_rng(121)
        zero = np.zeros(6)
        for q in rng.uniform(frames.lowerPositionLimit, frames.upperPositionLimit, (16, 6)):
            y = pin.computeJointTorqueRegressor(frames, data, q, rng.normal(size=6), rng.normal(size=6)).copy()
            y -= pin.computeJointTorqueRegressor(frames, data, q, zero, zero)
            if not np.allclose(y @ pi, y[:, cols] @ beta, rtol=1e-7, atol=1e-9):
                return False
        return True

    current = matches(model)
    if not current and ("static_frame" in static or not matches(regression_model(model))):
        raise ValueError("动力学基参数与物理惯量或 RS 关节模型不匹配")
    return model, bind_rs_gravity(model, static), current
