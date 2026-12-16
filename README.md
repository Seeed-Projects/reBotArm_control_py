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

Examples 11 and 12 default to the bundled 121-pose gravity fit. [Example 13](example/13_rs_gravity_identification.py) uses the [original Hopcan scripts](third_party/hopcan_static/README.md) and the same 121 target poses to fit an individual B601-RS with its stock empty gripper. Preview the plan offline with `.venv/bin/python example/13_rs_gravity_identification.py --dry-run`. Review the [collection instructions](README_zh.md#示例-13--rs-静力学与动力学两阶段辨识) before any hardware run. Enter `START` once to repeat batches with missing targets until all 121 pairs are collected. Three consecutive rounds without a new valid pair pause collection. Use `--resume` with the session directory to continue. The collector enables all seven motors and automatically restarts after each return to zero or cooldown. Keep the workspace clear and the emergency stop attended throughout. The upstream script bypasses SDK temperature monitoring.

Pass `--gravity-npz calibration/rs_gravity.npz` to either example 11 or 12 to select a local fit for that run. Add `--dry-run` to check the file offline. Omitting the option restores the bundled default.

### Optional two-stage identification

Example 13 also runs the [pinned Hopcan dynamics scripts](https://github.com/hopcan/Dynamic-Parameter-Identification/tree/07385b57ef650f918ce0e9456b5bb5972af559ad) from a separate checkout. Install the SciPy extra and preview both trajectories offline.

```bash
uv sync --extra identification --locked
git clone https://github.com/hopcan/Dynamic-Parameter-Identification.git ~/Dynamic-Parameter-Identification
git -C ~/Dynamic-Parameter-Identification checkout --detach 07385b57ef650f918ce0e9456b5bb5972af559ad
.venv/bin/python example/13_rs_gravity_identification.py --dynamic --dry-run
```

Use `--dynamic` to keep the bundled 121-pose gravity fit, add `--static-params FILE` to reuse a personal fit, or use `--all` to measure both on the same arm. `--static` retains the original static-only workflow. Review the full workspace and return path before hardware use. The dynamic stage requires a separate `DYNAMIC` confirmation and automatically re-enables between training and validation. Maintain independent support, a clear workspace and emergency-stop supervision throughout.

Pass `--params calibration/rs` or the path to the exported `rs_real_identified_params.npz` to examples 11 and 12. Both use the embedded static gravity fit. Example 12 also uses the fitted inertia for mass-based damping. Friction feedforward stays off. Neither the external checkout nor SciPy is required to load the result.
