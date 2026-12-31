# ReBot Arm DM 机械描述包

本目录是可独立复制的 B601-DM 机械描述资源。RS/DM 总体差异及跨引擎复用说明见上一级 [`README.md`](../README.md)。

```text
DM/
├── identified/
│   ├── dm_real_identified_params.npz
│   └── ReBot_Arm_DM_fixed_gripper.urdf
├── urdf/
│   └── ReBot_Arm_DM.urdf
└── meshes/
    ├── visual/             # 仅用于 URDF 渲染与配色的分件
    ├── collision/          # URDF 碰撞整件
    ├── shared/             # URDF 渲染与 MuJoCo 碰撞共用
    └── mujoco_collision/   # MuJoCo 夹指分段碰撞网格
```

- `urdf/ReBot_Arm_DM.urdf` 是当前 DM 主模型，包含机械臂与夹爪定义。
- `identified/` 为案例 11 和 12 提供原装空夹爪参考辨识结果。NPZ 包含独立的重力回归系数、偏置和六轴惯量，运行时不开启摩擦前馈。配套的固定夹爪 URDF 不依赖网格，用于校验关节顺序、轴向、安装位姿和工具帧。只加载这个 URDF 无法还原辨识后的重力补偿。
- `meshes/visual/` 包含 32 个用于 URDF 渲染和配色的分件。
- `meshes/collision/` 包含 10 个 URDF 碰撞整件。
- `meshes/shared/` 包含 4 个由 URDF 渲染和 MuJoCo 碰撞共用的夹指滑块、限位块网格。
- `meshes/mujoco_collision/` 包含 6 个 MuJoCo 使用的左右夹指前、中、后段碰撞网格。
- URDF 使用 `../meshes/...` 相对路径，不依赖 ROS package URI，复制整个 `DM/` 目录即可使用。
- ROS 2 运行时模型仍位于 `reBotArm_ros2_DM/src/rebotarm_bringup/description/`，两处模型更新后应同步核对。

TCP 为 `end_link`，J2、J3 命令范围均为 [−3.14, 0] rad。单侧夹指行程为 50 mm，左右坐标符号相反。齿轮 `pinion_joint` 跟随 `finger_left`，SDK 锁定这个无质量显示关节，保留六轴和两个夹指坐标。当前 URDF 共引用 46 个不同网格。保留 [来源许可证](../SOURCE_LICENSE.txt)。

从 SDK 仓库根目录加载模型。

```python
from pathlib import Path

urdf_path = Path("urdf/DM/urdf/ReBot_Arm_DM.urdf")
```
