"""reBot-DevArm 机器人模型加载模块 — 基于 Pinocchio。

urdf_path 和 end_effector_frame 从 hardware_yaml 指向的硬件配置文件中读取，
rebotarm.yaml 只提供 hardware_yaml 字段。
"""

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pinocchio as pin
import yaml

from .._resources import ASSETS

_cfg_dir = ASSETS / "config"
_global_cfg = _cfg_dir / "rebotarm.yaml"
_project_root = _cfg_dir.parent

_hw_cfg_cache: dict | None = None


def _hw_config() -> dict:
    """Load kinematics fields (urdf_path, end_effector_frame) from the hardware YAML."""
    global _hw_cfg_cache
    if _hw_cfg_cache is not None:
        return _hw_cfg_cache

    hw_yaml = ""
    if _global_cfg.exists():
        global_data = yaml.safe_load(_global_cfg.read_text()) or {}
        hw_yaml = global_data.get("hardware_yaml", hw_yaml)

    hw_path = _cfg_dir / hw_yaml
    if not hw_path.exists():
        raise FileNotFoundError(f"Hardware config not found: {hw_path}")

    _hw_cfg_cache = yaml.safe_load(hw_path.read_text()) or {}
    return _hw_cfg_cache


def _resolve_urdf(urdf_path: str | None = None) -> Tuple[str, List[str]]:
    if urdf_path is None:
        urdf_path = _hw_config().get("urdf_path", "")

    if not urdf_path:
        raise ValueError("urdf_path is empty. Set it in the hardware config file.")

    if not Path(urdf_path).is_absolute():
        urdf_path = str(_project_root / urdf_path)

    # URDFs in this repo use two mesh-path conventions:
    #   "../meshes/..." resolved from the URDF's own directory, and
    #   "meshes/..."    resolved from the package root (the URDF dir's parent).
    # Hand Pinocchio both so either convention resolves without per-URDF tweaks.
    urdf_dir = Path(urdf_path).resolve().parent
    package_dirs = [str(urdf_dir), str(urdf_dir.parent)]
    return urdf_path, package_dirs


def load_robot_model(urdf_path: str | None = None) -> pin.Model:
    path, _ = _resolve_urdf(urdf_path)
    model = pin.buildModelFromUrdf(str(path))
    # Both B601 variants include the display gear in the measured palm inertia.
    # Keep the two finger slides, but never expose a ninth, singular DOF.
    if model.existJointName("pinion_joint"):
        gear = model.getJointId("pinion_joint")
        if model.inertias[gear].mass != 0:
            raise ValueError("Expected a massless B601 display pinion")
        model = pin.buildReducedModel(model, [gear], pin.neutral(model))
    return model


def get_end_effector_frame() -> str:
    return _hw_config().get("end_effector_frame", "gripper_end")


def get_joint_count() -> int:
    model = load_robot_model()
    return model.nq


def get_joint_names(model: pin.Model) -> List[str]:
    return [n for n, j in zip(model.names[1:], model.joints[1:]) if j.idx_q >= 0]


def get_joint_limits(model: pin.Model) -> List[Tuple[float, float]]:
    limits = []
    for name in get_joint_names(model):
        jid = model.getJointId(name)
        index = model.joints[jid].idx_q
        lo, hi = float(model.lowerPositionLimit[index]), float(model.upperPositionLimit[index])
        limits.append((-np.inf, np.inf) if np.isinf(lo) and np.isinf(hi) else (lo, hi))
    return limits


def get_end_effector_frame_id(model: pin.Model) -> int:
    name = get_end_effector_frame()
    if not model.existFrame(name) and name in ("gripper_end", "end_link"):
        # An explicitly supplied model may be the other B601 variant.
        name = "end_link" if name == "gripper_end" else "gripper_end"
    if not model.existFrame(name):
        raise ValueError(f"Missing end-effector frame {name}")
    return model.getFrameId(name)


def get_arm_joint_count(model: pin.Model, end_frame_id: int | None = None) -> int:
    """Count scalar arm joints on the end frame's ancestor chain.

    Finger joints downstream of the end frame are excluded. The examples and
    solvers use a leading configuration slice, so reject models whose arm
    chain is not a contiguous scalar prefix rather than selecting other joints.
    """
    frame_id = get_end_effector_frame_id(model) if end_frame_id is None else end_frame_id
    if not isinstance(frame_id, (int, np.integer)) or not 0 <= frame_id < model.nframes:
        raise ValueError("Invalid end-effector frame index")
    chain = []
    joint_id = model.frames[frame_id].parentJoint
    while joint_id:
        chain.append(model.joints[joint_id])
        joint_id = model.parents[joint_id]
    chain.reverse()
    if not chain or any(j.nq != 1 or j.nv != 1 or j.idx_q != i or j.idx_v != i
                        for i, j in enumerate(chain)):
        raise ValueError("Arm chain must be a contiguous prefix of scalar joints")
    return len(chain)

def get_all_frame_names(model: pin.Model) -> List[str]:
    return [f.name for f in model.frames]


def pad_q_for_model(model: pin.Model, q: np.ndarray, controlled_joints: int | None = None) -> np.ndarray:
    nq = model.nq
    n_ctrl = controlled_joints if controlled_joints is not None else nq
    padded = np.zeros(nq)
    padded[:min(q.shape[0], n_ctrl)] = q[:min(q.shape[0], n_ctrl)]
    return padded
