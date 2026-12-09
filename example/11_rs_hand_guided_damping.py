#!/usr/bin/env python3
"""RS 手动拖动：辨识模型补偿重力，笛卡尔阻尼随末端速度产生阻力。

托稳机械臂，先用 --preflight 检查反馈。进入拖动后沿同一方向慢推、快推、
停住，比较阻力变化。停稳后输入 off 或 on 可比较纯重力补偿和带阻尼的手感。
输入 q 请求回零退出。
"""

import rs_hand_guidance as rs


if __name__ == "__main__":
    raise SystemExit(rs.main(
        description=__doc__,
        identified_dynamics=rs.DEFAULT_RS_IDENTIFICATION,
    ))
