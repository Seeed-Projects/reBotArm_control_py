# reBotArm Control

<p align="center">
  <strong>
    <a href="./README_zh.md">简体中文</a> &nbsp;|&nbsp;
    <a href="./README.md">English</a> &nbsp;|&nbsp;
    <a href="./README_JP.md">日本語</a>&nbsp;|&nbsp;
    <a href="./README_Fr.md">français</a>&nbsp;|&nbsp;
    <a href="./README_es.md">Español</a>
  </strong>
</p>

For complete usage instructions, please refer to the official wiki:

- **DM Version (Damiao Motors)**: [https://wiki.seeedstudio.com/rebot_arm_b601_dm_pinocchio_meshcat/](https://wiki.seeedstudio.com/rebot_arm_b601_dm_pinocchio_meshcat/)
- **RS Version (RobStride Motors)**: [https://wiki.seeedstudio.com/rebot_arm_b601_rs_pinocchio_meshcat/](https://wiki.seeedstudio.com/rebot_arm_b601_rs_pinocchio_meshcat/)

## Current RS model

The current RS URDF uses measured masses and centers of mass. The model totals 6.5503 kg. Each gripper finger weighs 55.9 g and has 0–50 mm of travel. [URDF source](urdf/RS/urdf/ReBot_Arm_RS.urdf)

## RS gravity calibration

Examples 11 and 12 default to the bundled 121-pose gravity fit. [Example 13](example/13_rs_gravity_identification.py) uses the [original Hopcan scripts](third_party/hopcan_static/README.md) and the same 121 target poses to fit an individual B601-RS with its stock empty gripper. Preview the plan offline with `.venv/bin/python example/13_rs_gravity_identification.py --dry-run`. Review the [collection instructions](README_zh.md#示例-13--为自己的-b601-rs-辨识静态重力参数) before any hardware run. Enter `START` once to repeat batches with missing targets until all 121 pairs are collected. Three consecutive rounds without a new valid pair pause collection. Use `--resume` with the session directory to continue. The collector enables all seven motors and automatically restarts after each return to zero or cooldown. Keep the workspace clear and the emergency stop attended throughout. The upstream script bypasses SDK temperature monitoring.

Pass `--gravity-npz calibration/rs_gravity.npz` to either example 11 or 12 to select a local fit for that run. Add `--dry-run` to check the file offline. Omitting the option restores the bundled default.
