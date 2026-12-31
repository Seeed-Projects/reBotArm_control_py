#!/usr/bin/env python3
"""RS 弹簧回位。末端位姿偏离开启阻抗时的参考位姿时，笛卡尔阻抗产生恢复力矩。
使用六轴流式反馈，目标为 250 Hz 发送 MIT 指令、100 Hz 更新重力和阻抗力矩。

托稳机械臂，直接启动。就绪后默认 OFF，保留重力补偿及 J3/J4 基础阻尼。
默认与案例 9 共用 calibration/rs/interactive.yaml 选定的模型和 MIT 调参。无配置时使用
calibration/rs/default.urdf 或内置 121 姿态模型及硬件增益。用 --urdf FILE 指定其他模型。
默认打开调参窗口。点击“开启阻抗”或输入 on 以当下姿态设置弹簧点。先 off 再 on 可重新设点。
默认采用末端等效质量阻尼及六关节弹簧。使用配套调参时，ON 渐入齿槽补偿，回弹时按实测运动补偿摩擦。
配套模型下，mass 模式根据水平回拉对高度的影响调整斜向回弹的 Z 向制动。
开启关节弹簧时，mass 模式在 J3 低速回弹中补偿摩擦峰，J3、J4 分别按关节角差与末端偏差
调节附加回拉和低速阻尼。停稳后摩擦补偿归零，齿槽补偿保留。弹簧点始终沿用开启时的位姿。
输入 off 同时关闭阻抗和这两项补偿，保留重力补偿及 J3/J4 基础阻尼。
加 --no-joint-impedance 仅使用末端阻抗。输入 release 标记松手，输入 q、按 Ctrl+C 或关闭窗口请求回零。
请提前备好零位承托。六轴目标均为 0°，实测均在 ±1° 内即确认并失能。
"""

import rs_hand_guidance as rs


if __name__ == "__main__":
    raise SystemExit(rs.main(
        description=__doc__,
        impedance=True,
        tuned_impedance=True,
        joint_impedance=True,
        default_impedance_limit=1.50,
        damping_mode="mass",
        damping_ratio=0.8,
        stiffness=(55., 50., 55., 3., 3., 3.),
        gains=(15., 15., 15., .7, .7, .7),
    ))
