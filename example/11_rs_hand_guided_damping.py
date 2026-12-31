#!/usr/bin/env python3
"""RS 手动拖动。笛卡尔阻尼随末端速度产生阻力。
使用六轴流式反馈，目标为 250 Hz 发送 MIT 指令、100 Hz 更新重力和笛卡尔阻尼。
默认与案例 9 共用 calibration/rs/interactive.yaml 选定的模型和 MIT 调参。无配置时使用
calibration/rs/default.urdf 或内置 121 姿态模型及硬件增益。用 --urdf FILE 指定其他模型。

托稳机械臂，启动后默认打开调参窗口，可调节阻尼和附加力矩限幅。就绪后默认 OFF，重力补偿和 J3/J4 基础阻尼生效。
点击“开启阻尼”或输入 on，手拖中也能切换。使用配套调参时，ON 同时渐入齿槽补偿，不补摩擦。
输入 off 关闭笛卡尔阻尼和齿槽补偿，保留关节基础阻尼。输入 q、按 Ctrl+C 或关闭窗口请求回零。
请提前备好零位承托。六轴目标均为 0°，实测均在 ±1° 内即确认并失能。
"""

import rs_hand_guidance as rs


if __name__ == "__main__":
    raise SystemExit(rs.main(description=__doc__))
