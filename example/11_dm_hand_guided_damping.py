#!/usr/bin/env python3
"""B601-DM 手动拖动。优先使用本机辨识，未安装时加载内置参数。
就绪后默认 OFF，仅重力补偿，六轴基础 Kd 均为 0。
停稳后输入 on 开启末端阻尼，off 关闭。输入 q 或关闭窗口会请求回零、卸力和失能。"""

import rs_hand_guidance as guidance


if __name__ == "__main__":
    raise SystemExit(guidance.main(
        description=__doc__, hardware="dm",
        base_kd=(0.,) * 6,
        gains=(4., 4., 4., .2, .2, .2),
    ))
