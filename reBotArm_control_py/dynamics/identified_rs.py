"""Use a rebot-dynamics-id RS export with the local arm and tool frames."""

from pathlib import Path

import numpy as np
import pinocchio as pin
import yaml

from .._resources import ASSETS
from .legacy_rs import calibrated_model


DEFAULT_RS_IDENTIFICATION = ASSETS / "urdf/RS/identified/joint_dynamics.yaml"


def load_identified_rs_model(control_model, export=DEFAULT_RS_IDENTIFICATION):
    """Return a six-axis model for the identified, fixed-gripper configuration."""
    export = Path(export)
    try:
        cfg = yaml.safe_load(export.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"无法解析辨识 YAML {export}：{error}") from error
    if not isinstance(cfg, dict) or cfg.get("model") != "rebot_rs" or cfg.get("schema_version") != 2:
        raise ValueError("需要 rebot_rs 的 schema_version 2 辨识导出")
    names = [f"joint{i}" for i in range(1, 7)]
    params = cfg["joints"]
    if [j["name"] for j in params] != names:
        raise ValueError("辨识参数的六轴名称或顺序不匹配")
    rotor = np.array([j["armature_kg_m2"] for j in params], dtype=float)
    source = calibrated_model((export.parent / cfg["calibrated_urdf"]).read_bytes())
    return bind_identified_rs_model(control_model, source, rotor)


def bind_identified_rs_model(control_model, source, rotor):
    """Validate an in-memory calibration while retaining SDK frames and limits."""
    names = [f"joint{i}" for i in range(1, 7)]
    if rotor.shape != (6,) or not np.all(np.isfinite(rotor) & (rotor >= 0)):
        raise ValueError("辨识转子惯量无效")
    fingers = ["gripper_joint1", "gripper_joint2"]
    if (source.nq != 6 or source.nv != 6 or list(source.names)[1:] != names
            or list(control_model.names)[1:] != names + fingers):
        raise ValueError("辨识 URDF 或本地 RS 关节链不匹配")
    local = pin.buildReducedModel(control_model, [control_model.getJointId(j) for j in fingers],
                                  pin.neutral(control_model))
    if local.nq != 6 or local.nv != 6 or not local.existFrame("gripper_end") or not source.existFrame("end_link"):
        raise ValueError("需要六轴 RS 模型及匹配的夹爪末端坐标系")
    # Joint poses and local Jacobians at zero establish the link frames and
    # signed screw axes. An inertia can only be copied between matching frames.
    sd, ld = source.createData(), local.createData()
    for model, data in ((source, sd), (local, ld)):
        pin.computeJointJacobians(model, data, pin.neutral(model))
    for i, name in enumerate(names, start=1):
        if (local.parents[i] != source.parents[i]
                or not ld.oMi[i].isApprox(sd.oMi[i], 1e-9)
                or not np.allclose(pin.getJointJacobian(local, ld, i, pin.LOCAL),
                                   pin.getJointJacobian(source, sd, i, pin.LOCAL), rtol=0., atol=1e-9)):
            raise ValueError(f"辨识 URDF 的 {name} 坐标系或轴向不匹配")
        inertia = source.inertias[i]
        if not np.all(np.isfinite(inertia.toDynamicParameters())) or inertia.mass <= 0:
            raise ValueError(f"{name} 辨识惯性参数无效")
        moments = np.linalg.eigvalsh(inertia.inertia)
        if moments[0] <= 0 or moments[2] > moments[0] + moments[1] + 1e-12:
            raise ValueError(f"{name} 辨识惯量不满足物理约束")
        # Joint 6 already includes the fixed end_link in the identified URDF.
        local.inertias[i] = inertia
    tool = local.frames[local.getFrameId("gripper_end")]
    end = source.frames[source.getFrameId("end_link")]
    if tool.parentJoint != end.parentJoint or not tool.placement.isApprox(end.placement, 1e-9):
        raise ValueError("辨识末端与本机夹爪坐标系不匹配")
    local.armature = rotor
    return local
