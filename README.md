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

## B601-DM guidance and impedance

Examples 11 and 12 include a [reference fit](urdf/DM/identified/) for a B601-DM with the stock empty gripper. No separate calibration download is needed. Verify the selected path and settings offline first.

```bash
.venv/bin/python example/11_dm_hand_guided_damping.py --dry-run
.venv/bin/python example/12_dm_cartesian_impedance.py --dry-run
.venv/bin/python example/12_dm_cartesian_impedance.py --hand-guided --dry-run
```

An explicit `--params FILE` takes priority over a local `calibration/dm/dm_real_identified_params.npz`, followed by the bundled fit. Keep the matching `ReBot_Arm_DM_fixed_gripper.urdf` beside the NPZ. An incomplete local pair or failed validation stops startup before connecting. Move both local files away to restore the bundled fit. For the original URDF, add `--dm-urdf` to example 11 or to example 12 with `--hand-guided`.

**Example 12 defaults to an isolated bench with a 5.0 N·m added torque limit. Never move the arm by hand in this mode.** Use `--hand-guided` for manual operation. Verify the arm's zero positions, gripper and load, provide independent support and clear the return path. Use `--preflight` for a read-only hardware check. During a live run, the motors are enabled even with impedance off.

## Current RS model

The current RS URDF uses measured masses and centers of mass. The model totals 6.5503 kg. Each gripper finger weighs 55.9 g and has 0–50 mm of travel. [URDF source](urdf/RS/urdf/ReBot_Arm_RS.urdf)

## RS gravity calibration

Unless a local default is set, examples 11 and 12 load the bundled `urdf/RS/identified/ReBot_Arm_RS_121.urdf` by default, including gravity, six joint offsets and inertia. [Example 13](example/13_rs_gravity_identification.py) uses the [original Hopcan scripts](third_party/hopcan_static/README.md) and the same 121 target poses to fit an individual B601-RS with its stock empty gripper. Preview the plan offline with `.venv/bin/python example/13_rs_gravity_identification.py --dry-run`. Review the [collection instructions](README_zh.md#示例-13--rs-静力学与动力学两阶段辨识) before any hardware run. Enter `START` once to repeat batches with missing targets until all 121 pairs are collected. Three consecutive rounds without a new valid pair pause collection. Use `--resume` with the session directory to continue. The collector enables all seven motors and automatically restarts after each return to zero or cooldown. Keep the workspace clear and the emergency stop attended throughout. The upstream script bypasses SDK temperature monitoring.

Example 13 automatically exports a single extended URDF after fitting. Use `calibration/rs_gravity.urdf` for a new static fit or `calibration/rs/ReBot_Arm_RS_identified.urdf` for a two-stage fit. By default, both workflows keep the NPZ as well. Use `--output calibration/my_rs.urdf` to publish only the URDF. Existing exports are never overwritten.

To make a verified fit the local default for both examples, run the `install` command printed by example 13. For a static fit, run `install -Dm644 calibration/rs_gravity.urdf calibration/rs/default.urdf` from the repository root. This replaces the local default. Alternatively, add `--output calibration/rs/default.urdf` to the first fit. Explicit model options take priority. Move the local file away to restore the bundled fit. Invalid local files stop startup.

The bundled [121-pose URDF](urdf/RS/identified/ReBot_Arm_RS_121.urdf) is ready to use. Check both examples offline with the commands below. To regenerate a copy in `calibration/rs/`, run `.venv/bin/python example/13_rs_gravity_identification.py --export-urdf`. To convert an existing fit, pass its NPZ path after `--export-urdf`. Converting a two-stage fit requires the Hopcan checkout described below.

```bash
.venv/bin/python example/11_rs_hand_guided_damping.py --dry-run
.venv/bin/python example/12_rs_cartesian_impedance.py --dry-run
```

Copy just the URDF to another SDK installation. The six-axis fixed-gripper model needs no external meshes. The `<rebot_identification>` extension preserves the independent gravity fit, six joint offsets and inertia data. Standard URDF readers ignore the extension and cannot reproduce the full gravity compensation. Examples 11 and 12 check the model and checksum before connecting to CAN. If the default URDF is missing or invalid, startup stops before connecting to CAN. Use `--urdf FILE` to select another extended URDF, `--gravity-model static-121` for the original bundled NPZ or `--gravity-npz FILE` for a custom static NPZ.

### Optional two-stage identification

Example 13 also runs the [pinned Hopcan dynamics scripts](https://github.com/hopcan/Dynamic-Parameter-Identification/tree/07385b57ef650f918ce0e9456b5bb5972af559ad) from a separate checkout. Install the SciPy extra and preview both trajectories offline.

```bash
uv sync --extra identification --locked
git clone https://github.com/hopcan/Dynamic-Parameter-Identification.git ~/Dynamic-Parameter-Identification
git -C ~/Dynamic-Parameter-Identification checkout --detach 07385b57ef650f918ce0e9456b5bb5972af559ad
.venv/bin/python example/13_rs_gravity_identification.py --dynamic --dry-run
```

Use `--dynamic` to keep the bundled 121-pose gravity fit, add `--static-params FILE` to reuse a personal fit, or use `--all` to measure both on the same arm. `--static` retains the original static-only workflow. Review the full workspace and return path before hardware use. The dynamic stage requires a separate `DYNAMIC` confirmation and automatically re-enables between training and validation. Maintain independent support, a clear workspace and emergency-stop supervision throughout.

Use `--urdf calibration/rs/ReBot_Arm_RS_identified.urdf` in examples 11 and 12. The original `--params calibration/rs` option still loads the fused NPZ. Both use the embedded static gravity fit. Example 12 also uses the fitted inertia for mass-based damping. Friction feedforward stays off. Neither the external checkout nor SciPy is required to load the result.
