#!/usr/bin/env python3
"""RS 弹簧回位：末端位姿偏离开启阻抗时的参考位姿时，笛卡尔阻抗产生恢复力矩。

托稳机械臂，直接启动。就绪后默认 OFF，使用空夹爪 121 姿态带偏置重力补偿及 J3/J4 基础阻尼。
优先加载本机 calibration/rs/default.urdf，未设置时使用内置 ReBot_Arm_RS_121.urdf。用 --urdf FILE 指定其他扩展 URDF，或用 --gravity-model static-121 加载原版 NPZ。
默认打开调参窗口。停稳后点击“开启阻抗”或输入 on 设置弹簧点。默认采用末端等效质量阻尼及六关节弹簧。
加 --no-joint-impedance 仅使用末端阻抗。输入 release 标记松手，输入 q 或关闭窗口请求回零退出。
"""

import rs_hand_guidance as rs


if __name__ == "__main__":
    raise SystemExit(rs.main(
        description=__doc__,
        impedance=True,
        joint_impedance=True,
        default_impedance_limit=1.50,
        damping_mode="mass",
        damping_ratio=0.8,
        stiffness=(55., 50., 55., 3., 3., 3.),
        gains=(15., 15., 15., .7, .7, .7),
    ))
