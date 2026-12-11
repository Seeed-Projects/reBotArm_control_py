#!/usr/bin/env python3
"""RS 弹簧回位：末端位姿偏离启动参考时，笛卡尔阻抗产生恢复力矩。

先用 --preflight 检查反馈。托稳至就绪，轻推末端后撤去推力，观察回位误差。
默认采用辨识模型、末端等效质量阻尼及六关节弹簧。可加 --ui 调参，
或加 --no-joint-impedance 仅使用末端阻抗。输入 release 标记松手，输入 q 请求回零退出。
"""

import rs_hand_guidance as rs


if __name__ == "__main__":
    raise SystemExit(rs.main(
        description=__doc__,
        impedance=True,
        joint_impedance=True,
        default_impedance_limit=1.50,
        identified_dynamics=rs.DEFAULT_RS_IDENTIFICATION,
        damping_mode="mass",
        damping_ratio=0.8,
        stiffness=(55., 50., 55., 3., 3., 3.),
        gains=(15., 15., 15., .7, .7, .7),
    ))
