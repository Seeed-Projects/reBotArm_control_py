#!/usr/bin/env python3
"""B601 案例 8 · 笛卡尔轨迹交互控制。

    uv run python example/8_arm_traj_control.py

输入 x y z [roll pitch yaw [duration]]，单位为米、弧度、秒。省略姿态时保持当前方向。
state / end_state 查询状态，g <pos> 操作夹爪，q / quit / exit / Ctrl+C 请求关节回零并退出。
默认连接真机并使能。加 --check-only 0.3 0 0.4 仅离线规划。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from example import b601_interactive


def main(argv=()):
    return b601_interactive.main(8, argv)


if __name__ == "__main__":
    raise SystemExit(b601_interactive.run_cli(8))
