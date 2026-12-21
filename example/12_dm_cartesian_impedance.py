#!/usr/bin/env python3
"""B601-DM 笛卡尔阻抗。就绪后默认 OFF，六轴基础 Kd 为 0，仅重力补偿。停稳后输入 on 捕获当前位姿作为弹簧参考。
默认叠加六轴关节弹簧。输入 off 关闭阻抗，输入 q 或关闭窗口会请求回零、卸力和失能。"""

import rs_hand_guidance as guidance


if __name__ == "__main__":
    raise SystemExit(guidance.main(
        description=__doc__, hardware="dm", impedance=True, joint_impedance=True,
        base_kd=(0.,) * 6, joint_stiffness=2.5,
        damping_mode="mass", damping_ratio=.6,
        stiffness=(45., 45., 55., 2., 2., 2.),
    ))
