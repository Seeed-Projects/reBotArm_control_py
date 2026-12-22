#!/usr/bin/env python3
"""B601-DM 笛卡尔阻抗。默认使用隔离台架设置，禁止手拖。优先使用本机辨识，未安装时加载内置参数。
普通手动拖动请指定 --hand-guided。启动时阻抗 OFF，电机已使能并补偿重力。
停稳后输入 on 记录弹簧参考，off 关闭阻抗，q 或关闭窗口请求回零退出。"""

import rs_hand_guidance as guidance


if __name__ == "__main__":
    raise SystemExit(guidance.main(
        description=__doc__, hardware="dm", impedance=True, joint_impedance=True,
        base_kd=(0.,) * 6, joint_stiffness=3.0, joint_damping=.10,
        default_impedance_limit=guidance.DM12_BENCH_TORQUE_LIMIT,
        damping_mode="mass", damping_ratio=.6,
        stiffness=(45., 45., 55., 2., 2., 2.),
    ))
