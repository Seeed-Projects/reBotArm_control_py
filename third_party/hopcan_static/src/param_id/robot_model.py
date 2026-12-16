"""构建 Pinocchio 模型（reBot 6R 机械臂）。"""

from pathlib import Path

import pinocchio as pin

_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_URDF = _ROOT / "reBot-B601-RS_fixend" / "urdf" / "ReBot_Arm_RS_sim.urdf"


def build_model(urdf_path=None):
    """返回 (model, data, names, urdf)。names 为 6 个运动关节名。"""
    urdf = Path(urdf_path) if urdf_path else DEFAULT_URDF
    model = pin.buildModelFromUrdf(str(urdf))
    data = model.createData()
    names = [model.names[j] for j in range(1, model.njoints)]
    return model, data, names, urdf