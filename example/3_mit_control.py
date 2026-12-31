#!/usr/bin/env python3
"""
reBotArm MIT 控制（全部关节，测试模式）。
输入: 6 个 arm 关节角度（度）；有夹爪时可额外输入夹爪角度
RS 正常退出时用原模式从实测姿态回零，夹爪保持开度。
所有关节统一 MIT 模式，每周期同步发送。

MIT control for all joints (test mode).
Input: All joint angles (degrees), space-separated
All joints use MIT mode, synchronized sending every cycle.

用法 / Usage:
    python example/3_mit_control.py [rebotarm_dm.yaml | rebotarm_rs.yaml]

示例 / Examples:
    30 0 0 0 0 0        # 仅更新 arm；夹爪保持当前目标 / arm only; gripper target unchanged
    30 0 0 0 0 0 2.0    # arm + 夹爪 / arm + gripper

当前 RS/DM 默认配置都包含 1 个夹爪电机，因此 6 个值只更新 arm，7 个值会同时更新夹爪。

Both default RS/DM configurations include one gripper motor. Six values update
the arm only; seven values also update the gripper.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from example.b601_joints import run
from reBotArm_control_py.actuator import RebotArm


if __name__ == "__main__":
    hardware = sys.argv[1] if len(sys.argv) > 1 else None
    run(RebotArm(hardware), mit=True)
