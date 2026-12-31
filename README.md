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

## B601 motion and external identification

[Motion guide in Chinese](docs/b601_motion_zh.md) · [Validation and limitations](docs/b601_validation_zh.md) · [Model provenance](urdf/README.md) · [Runnable RS and DM example](example/sim/b601_motion.py)

[Import a measured PolicyIK pair](example/import_policyik_calibration.py) or use [13 cogging calibration](example/13_ripple_calibrate.py) and [14 MIT tuning](example/14_mit_autotune.py) in this SDK. Both calibration examples default to offline checks. See the [calibration and reuse guide](docs/b601_calibration_zh.md).

RS examples 7, 8, 9, 10, 11 and 12 use the model and MIT profile selected in [the local configuration](docs/b601_calibration_zh.md#案例-789101112-共用本机参数) at `calibration/rs/interactive.yaml`. **Running these examples without arguments enables the hardware.** Before hand guiding, support the unloaded arm and prepare a support at home.

In RS examples 9–12, stop the arm and clear the entire return path before pressing `q` or Ctrl+C. The controller follows a direct quintic return to 0° on all six axes. It skips the full path preflight and checks each proposed step against the collision model before sending it. A blocked step can pause the return partway through. To confirm home, every axis must report a position within ±1° after the first complete set of zero commands and no later than 0.5 s after that write. The controller disables immediately on confirmation.

[Example 14](example/14_tcp_point_orbit.py) draws circles or pivots about a fixed TCP. [Example 15](example/15_cartesian_square_lin.py) follows four straight edges. Both default to offline planning. In RS MIT mode they automatically use the same `calibration/rs/interactive.yaml` pair as examples 7–12. Use `--policyik-full` for the complete PolicyIK paths. To override the pair, pass matching `--identified-urdf` and `--mit-profile` files. See the [setup and test guide](docs/b601_shapes_zh.md) before using `--real`, which enables the motors and starts motion automatically. Use `--sim` for an in-memory MuJoCo run.

`RebotArmEndPose` retains `start()`, `move_to_ik()`, `move_to_traj()` and `end()`. Point-to-point IK now follows a synchronized, jerk-limited path checked against the floor and robot geometry. `move_to_pose()` accepts a free-orientation target with `position_only=True`. `move_linear_pose()` keeps the current orientation when RPY is omitted. Use `follow_joint_trajectory()` for explicit waypoints. A successful submission accepts a plan. Check `wait_until_idle(timeout)` for measured arrival and `last_error` for a rejection or fault. Positions are in metres, angles in radians and times in seconds.

The following commands use only the in-memory MuJoCo drives. Run them from the repository root.

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-b601"
uv sync --frozen --python 3.11 --extra simulation --extra test
"$UV_PROJECT_ENVIRONMENT/bin/python" -m example.sim.b601_motion --arm rs
"$UV_PROJECT_ENVIRONMENT/bin/python" -m example.sim.b601_motion --arm dm
"$UV_PROJECT_ENVIRONMENT/bin/python" -m reBotArm_control_py.simulation.benchmark --out artifacts/b601/quick --cases timed large line pose_line retarget
"$UV_PROJECT_ENVIRONMENT/bin/python" -m reBotArm_control_py.simulation.report --out artifacts/b601/quick
```

Open `artifacts/b601/quick/index.html` for plots, metrics and per-tick CSVs. The default modes are RS MIT and DM POS_VEL. DM requires explicit `--mode mit` for torque feedforward. Pass `--identified-urdf FILE` for a matching external Hopcan fixed-tool model and optionally `--identified-npz FILE` for its two-stage archive. The new controller defaults to official nominal inertias. For RS hand guiding without a local pair, examples 9–12 look for `calibration/rs/default.urdf` and fall back to the bundled 121-pose fit with hardware gains.

**Offline validation only.** Hardware examples below may open a bus, enable motors or return home. The new `simulation.preflight` uses caller-supplied angles and has no hardware transport. The existing examples' `--preflight` accesses hardware.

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

After takeover, RS examples 11 and 12 use streamed encoder feedback for startup, hand guiding and regular homing. The target rates are 250 Hz for six-axis MIT writes and 100 Hz for feedback, gravity and Cartesian torque updates. The terminal reports measured rates on exit. The `stream.phases` section of the adjacent `.home.json` file also records maximum intervals. The impedance CSV contains one row per processed guidance sample.

With a matched local URDF and MIT profile, RS example 11 adds cogging compensation when damping is ON. RS example 12 adds cogging compensation and assists motion back toward the spring reference using the fitted friction model. These terms ramp in over 100 ms and share the existing added torque limit with the original task. They are inactive during startup, OFF and homing. The [guidance log fields](docs/b601_calibration_zh.md#手拖补偿和日志) separate these terms from gravity.

With that profile, example 12 increases damping during fast returns in the default `mass` mode. When the tool rises on a diagonal return, the controller uses the inertia model to estimate how much horizontal forces accelerate it upward. It gives vertical braking priority within the existing torque budget. With joint springs on, J3 receives extra friction compensation during slow returns. J3 and J4 each use their own angular error and the tool pose error to adjust spring assistance and damping. Sliding compensation fades to zero at rest while cogging compensation remains active. The `fixed` mode keeps constant damping. The `release` command only marks the log.

Use the panel or enter `on` and `off` while guiding. Example 12 sets its spring reference when you switch from OFF to ON. Crossing a joint boundary keeps the selected mode and reference. The controller blocks outward task torque at that joint and retains inward restoring torque. The panel identifies the affected joints. Check `stream.mode_events` in the same JSON file for recent switch commands and boundary changes.

The current RS URDF uses measured masses and centers of mass. The model totals 6.5503 kg. Each gripper finger weighs 55.9 g and has 0–50 mm of travel. [URDF source](urdf/RS/urdf/ReBot_Arm_RS.urdf)

## RS gravity calibration

Use `--resume SESSION --dry-run` with [Example 13](example/13_rs_gravity_identification.py) to check saved progress offline. With the arm supported and disabled, other controllers stopped and the workspace clear, run `--check-disabled --channel can0` separately for signed motor angles. This opens CAN and temporarily switches active reporting on and off without enabling the motors, commanding motion or writing zero points.

For one attended run, use `--all --auto-real` in a local terminal. **The motors may enable and move without further input.** The arm must start in its normal supported position with an empty gripper. Before launching each batch, the wrapper checks disabled feedback, stillness, faults, temperature and the approach from the measured arm pose. It no longer compares all seven motor positions to a fixed zero window. The run ends after static identification, dynamic training, validation and model export. It does not run the ripple calibration, MIT tuning or drawing examples. Resume only on the same unit with the original zero points and configuration.

Unless a local default is set, examples 11 and 12 load the bundled `urdf/RS/identified/ReBot_Arm_RS_121.urdf` by default, including gravity, six joint offsets and inertia. [Example 13](example/13_rs_gravity_identification.py) uses the [Hopcan scripts](third_party/hopcan_static/README.md) with Hopcan’s original [100-pose plan](third_party/hopcan_static/results/hardware_rs/rs_hw_static_plan.csv) to fit an individual B601-RS with its stock empty gripper. Preview the plan offline with `.venv/bin/python example/13_rs_gravity_identification.py --dry-run`. Review the [collection instructions](README_zh.md#示例-13--rs-静力学与动力学两阶段辨识) before any hardware run. In interactive mode, enter `START` for one pass of 100 poses. Each pose yields two measurements. If any pairs are missing, the SDK saves progress and stops. Use `--resume` on the same arm to rerun the original plan and fill in the missing pairs. The collector enables all seven motors and can automatically restart after cooldown. Keep the workspace clear and the emergency stop attended throughout. The upstream script bypasses SDK temperature monitoring.

Example 13 automatically exports a single extended URDF after fitting. Use `calibration/rs_gravity.urdf` for a new static fit or `calibration/rs/ReBot_Arm_RS_identified.urdf` for a two-stage fit. By default, both workflows keep the NPZ as well. Use `--output calibration/my_rs.urdf` to publish only the URDF. Existing exports are never overwritten.

To make a verified fit the local default for both examples, run the `install` command printed by example 13. For a static fit, run `install -Dm644 calibration/rs_gravity.urdf calibration/rs/default.urdf` from the repository root. This replaces the local default. Alternatively, add `--output calibration/rs/default.urdf` to the first fit. Explicit model options take priority, followed by the model and gains selected in `calibration/rs/interactive.yaml`. Without that selection, RS examples 9, 10, 11 and 12 use `calibration/rs/default.urdf` or the bundled fit with hardware gains. Invalid selected files stop startup.

The bundled [121-pose URDF](urdf/RS/identified/ReBot_Arm_RS_121.urdf) is ready to use. Check both examples offline with the commands below. To regenerate a copy in `calibration/rs/`, run `.venv/bin/python example/13_rs_gravity_identification.py --export-urdf`. To convert an existing fit, pass its NPZ path after `--export-urdf`. Converting a two-stage fit requires the Hopcan checkout described below.

```bash
.venv/bin/python example/11_rs_hand_guided_damping.py --dry-run
.venv/bin/python example/12_rs_cartesian_impedance.py --dry-run
```

Copy just the URDF to another SDK installation. The six-axis fixed-gripper model needs no external meshes. The `<rebot_identification>` extension preserves the independent gravity fit, six joint offsets and inertia data. Standard URDF readers ignore the extension and cannot reproduce the full gravity compensation. Examples 11 and 12 check the model and checksum before connecting to CAN. If the default URDF is missing or invalid, startup stops before connecting to CAN. Use `--urdf FILE` to select another extended URDF, `--gravity-model static-121` for the original bundled NPZ or `--gravity-npz FILE` for a custom static NPZ.

### Optional two-stage identification

Both stages of example 13 are based on [Hopcan Parameter-Identification at b7fda9b](https://github.com/hopcan/Parameter-Identification/tree/b7fda9b10dbfb496b41e1b132d32cc1034b23375). The [static subset](third_party/hopcan_static/README.md) ships with the SDK. The dynamic stage uses a local checkout. If you already have one, skip the clone and pass its root or its `Dynamic-Parameter-Identification` subdirectory to `--hopcan-dir`.

Both stages use the same six-axis, fixed-gripper RS model and [Hopcan MIT collection gains](third_party/hopcan_static/config/rebotRS.yaml). The dynamic collector takes its configuration from the selected dynamic checkout. Example 13 checks the model and configuration hashes for both stages, as well as the dynamic scripts and trajectories. Repeat the offline preview after updating Hopcan. Static collection uses the original 100 poses in order and the collector’s default speeds. Transfers and returns use a 0.40 rad/s interpolation limit. The final approach keeps Hopcan’s 0.30 rad/s cap. The separate three-second driver sequence before disabling still commands J3 and J4 to +0.30 and +0.10 rad on RS. Start a new session when changing plans. The bundled historical fit is unchanged. The `--speed` multiplier applies only to the dynamic stage.

```bash
uv sync --extra identification --locked
git clone --branch main https://github.com/hopcan/Parameter-Identification.git ~/hopcan-b601
.venv/bin/python example/13_rs_gravity_identification.py --dynamic --dry-run
```

Use `--dynamic` to keep the bundled 121-pose gravity fit, add `--static-params FILE` to reuse a personal fit, or use `--all` to measure both on the same arm. `--static` retains the original static-only workflow. Review the full workspace and return path before hardware use. Interactive mode asks for `DYNAMIC` before collection. Using `--all --auto-real` skips both operator prompts. Both modes automatically re-enable between training and validation. Maintain independent support, a clear workspace and emergency-stop supervision throughout.

Preview and collection copy Hopcan’s five-segment training CSV (3082 points) and validation CSV (1390 points) unchanged. The upstream plan already omits the fourth excitation and both transitions where the gripper housing could contact the upper arm. For recordings matching the old 3482-point plan, `--fit-dynamic` removes that motion before filtering and differentiates each retained block separately. The raw recordings remain unchanged. See `preprocessing.json` in the new session for the excluded indices and block lengths.

Use `--urdf calibration/rs/ReBot_Arm_RS_identified.urdf` in examples 11 and 12. The original `--params calibration/rs` option still loads the fused NPZ. Both use the embedded static gravity fit. Example 12 also uses the fitted inertia for mass-based damping. Friction feedforward stays off. Neither the external checkout nor SciPy is required to load the result.
