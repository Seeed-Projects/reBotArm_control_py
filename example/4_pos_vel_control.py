#!/usr/bin/env python3
"""
reBotArm POS_VEL 控制（全部关节，测试模式）。
输入: arm 关节角度（度）；有夹爪时可额外输入夹爪角度
RS 正常退出时用原模式从实测姿态回零，夹爪保持开度。
所有关节统一 POS_VEL 模式，每周期同步发送。

POS_VEL control for all joints (test mode).
Input: Arm joint angles (degrees), optionally followed by gripper angles
All joints use POS_VEL mode, synchronized sending every cycle.

用法 / Usage:
    python example/4_pos_vel_control.py

示例 / Examples:
    30 0 0 0 0 0        # 仅更新 arm；夹爪保持当前目标 / arm only; gripper target unchanged
    30 0 0 0 0 0 2.0    # arm + 夹爪（如果配置了 gripper）/ arm + gripper (if configured)
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from example.b601_joints import run
from reBotArm_control_py.actuator import RebotArm


if __name__ == "__main__":
    run(RebotArm(), mit=False)
