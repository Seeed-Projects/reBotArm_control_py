# B601-RS 机械描述

当前 [官方 URDF](urdf/ReBot_Arm_RS.urdf) 使用 `../meshes/visual/step_*.stl` 中 42 个独立文件，40 个同时用于碰撞。原先的其他网格仍保留，不能按目录总文件数统计当前模型。复制模型时保留相对路径和 [来源许可证](../SOURCE_LICENSE.txt)。

全机含底座 6.5503 kg，单指 55.9 g，行程 0–50 mm。J2 和 J3 下限为 0 rad。TCP 为 `gripper_end`。直接解析原始 URDF 会看到额外的 `pinion_joint`。SDK 将它锁定，保留六个控制轴和两个被动夹指。

`identified/` 的 112、121 点结果和关节动力学配置供原有重力与阻抗工具使用。新控制器仅在显式传入外部文件时加载对应辨识。详见 [双机型说明](../README.md) 和 [使用手册](../../docs/b601_motion_zh.md)。
