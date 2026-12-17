#!/usr/bin/env python3
"""RS 手动拖动默认使用空夹爪 121 姿态带偏置重力补偿，笛卡尔阻尼随末端速度产生阻力。
使用 --urdf FILE 加载案例 13 导出的扩展 URDF，使用 --gravity-model static 切回 112 姿态带偏置版。

托稳机械臂，启动后默认打开调参窗口，可调节阻尼和附加力矩限幅。就绪后默认 OFF，重力补偿和 J3/J4 基础阻尼生效。
停稳后点击“开启阻尼”或输入 on，再沿同一方向慢推、快推、停住，比较阻力变化。
输入 off 关闭笛卡尔阻尼，保留关节基础阻尼。输入 q 或关闭窗口请求回零退出。
"""

import rs_hand_guidance as rs


if __name__ == "__main__":
    raise SystemExit(rs.main(description=__doc__))
