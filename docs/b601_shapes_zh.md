# B601 画圆和矩形试机

本仓库的 [14 绕圈与定尖](../example/14_tcp_point_orbit.py) 和 [15 直线矩形](../example/15_cartesian_square_lin.py) 用 `--policyik-full` 选择完整轨迹。无需启动其他仓库、加载 PPO 或先运行案例 7、8。

## 复用已测的 PolicyIK 13、14 参数

RS MIT 默认加载 `calibration/rs/interactive.yaml` 选定的模型、增益和补偿，与案例 7～12 共用。离线、仿真和真机使用同一选择。画圆入口是 `14_tcp_point_orbit.py`，调参入口 `14_mit_autotune.py` 保持原用法。

没有本机配置时沿用标称动力学和硬件增益。加 `--no-local-pair` 可以临时跳过本机配置。显式传入 `--identified-urdf`、`--identified-npz` 或 `--mit-profile` 中任何一项都会跳过自动选择。手动换一套调参时应同时指定配套的 URDF 和 YAML。只传 URDF 时使用硬件增益。DM 和 POS_VEL 不会自动读取 RS 参数。

## 用本机参数跑完整动作

```bash
cd ~/reBotArm_control_py
PY=.venv-b601/bin/python
"$PY" example/14_tcp_point_orbit.py --arm rs --policyik-full --check-only
"$PY" example/15_cartesian_square_lin.py --arm rs --policyik-full --check-only
```

以上仅做离线规划。使用[本机标定参数](b601_calibration_zh.md#用现有参数复测案例-15)时，请核对启动信息中的机型、频率、动力学来源、模型和 MIT 调参文件的摘要。两例从零位规划，真机接管后用实际反馈重新规划。

- **14** 沿用 [PolicyIK 12](https://github.com/LAN-GER/Rebot-PolicyIK/blob/5d43b156328d4e504aeb4203e2f04c60736853de/examples/12_tcp_point_orbit.py) 的组合动作。中心 (300, 0, 300) mm，基准 RPY (0, 25, 0)°。按顺序做圆锥、俯仰、偏航、滚转，再在 YZ、XY 平面各画半径 60 mm 的圆。每段两次，倾角幅度 25°、滚转幅度 50°，关节速度上限 45°/s。圆锥和两个圆各有半圈进出过渡，三段各 144 个目标。单轴摆动各 72 个目标。六段共 648 个目标，规划器在起停处加密采样，运行时保持各段内部连续。
- **15** 沿用 [PolicyIK 15](https://github.com/LAN-GER/Rebot-PolicyIK/blob/5d43b156328d4e504aeb4203e2f04c60736853de/examples/15_cartesian_square_lin.py) 的两个 160 mm 正方形，关节速度上限 40°/s。先去 (300, 80, 440) mm 画正面 YZ，再去 (360, 80, 80) mm 画水平 XY。每面四条直线回到该面起点。**水平面夹爪朝下，TCP 的 Z = 80 mm，实际工具与台面间隙需现场核对。**

两例的 IK、连续样条、速度规划、反馈、MIT 力矩前馈和回零均由本仓库的 `RebotArmEndPose` 执行。运动时长和关节指令随本地规划与反馈变化。显式传入的 `--mode`、`--planes`、尺寸和速度参数会覆盖预设的对应值。

**真机命令会直接使能并自动运动，没有二次确认。** 先按[试机前确认](#试机前确认)和 [Seeed 操作说明](https://wiki.seeedstudio.com/rebot_arm_b601_rs_policyik/) 核对固定、承托、线缆、腕肘扫掠范围、转场和回零路径，保持硬件急停可用。接下来在同一终端逐项执行。

```bash
"$PY" example/14_tcp_point_orbit.py --arm rs --policyik-full --real
```

确认 14 正常回零、失能退出并核对水平面净空后，再单独运行 15。

```bash
"$PY" example/15_cartesian_square_lin.py --arm rs --policyik-full --real
```

## RS 从头采集和试机

本机从头重采并继续做齿槽、调参和两面方形，见[1.0 倍速动态采集及配套命令](b601_calibration_zh.md#从头采集并复测-15)。下文另列默认 0.5 倍速动态采集方式。

如果需要为眼前的 RS 建立一套可追溯的新参数，运行[案例 13](../example/13_rs_gravity_identification.py)的 `--all`。它先做双向静态采集，再锁定本轮静态结果做动态训练和独立验证。`--dynamic` 单独使用默认复用内置静态文件。已有正确零位时，重新辨识无需再次写零位。

**现场条件**　这套路线只供原装空夹爪 B601-RS 使用。请按 [RS 操作说明](https://wiki.seeedstudio.com/rebot_arm_b601_rs_pinocchio_meshcat/) 核实安装、通信、零位和驱动模式。停止其他控制程序，确认七轴失能、静止，处于已校准的零位附近。固定底座，准备零位承托、独立防坠及硬件急停。检查动态段、静态采集和回程的全部空间与线缆。动态训练的 J3 最大约 172°，人员须全程离开扫掠范围，有人在急停处值守。

**原采集器直接控制电机，绕过 SDK 的运动保护与连续温度保护。** 批次间会检查失能和温度，冷却后可能自动重新使能。采集时 Ctrl+C 可能仍会尝试回零，不能代替硬件急停。不要把批次切换或暂时停止当作整套采集已经结束。

Hopcan 统一仓库的动态训练计划已去掉曾发生自碰的原第 4 段折叠激励及进出过渡。案例 13 直接读取该计划。先用 `--all --dry-run` 核对静态 100 个目标、训练 3082 点、验证 1390 点。旧的 3482 点轨迹仅供历史记录离线处理。曾经自碰的设备应先停机检查机械结构、线缆和零位，确认状态再试机。已有同机静态数据和两组完整动态记录时，可先[离线重新拟合](../README_zh.md#动态阶段准备)。

以下为本机终端命令，`--output` 使用本轮的新文件名。静态采集前现场输入 `START`，动态阶段前再次核对现场再输入 `DYNAMIC`。

```bash
cd ~/reBotArm_control_py
PY=.venv-b601/bin/python
FIT=calibration/rs/rs_five_segments.urdf
"$PY" example/13_rs_gravity_identification.py --all --channel can0 --speed 0.5 --output "${FIT%.urdf}.npz"
```

1. 静态按 Hopcan 原顺序采集一轮 100 个姿态，每点双向测量。转场和回零插值峰速 0.40 rad/s，最后接近目标最高 0.30 rad/s。查看 `已采 …/100` 和 `logs/rs_gravity_identification/<会话>/missing.txt`。漏点时自动暂停。按本轮打印的同机续采命令重跑原计划，使用同一台机械臂、夹爪和通道。
2. 静态拟合产生 `fit_*/rs_gravity.npz`、对应扩展 URDF 和 `comparison.csv`。`--speed 0.5` 只影响动态段，两段计划时间约为 123 秒和 56 秒，另计准备、回零、冷却和拟合。动态阶段中断时，使用程序打印的“复用本轮静态结果的动态采集命令”。两组记录完整而拟合失败时可用“仅重新拟合”命令，保留本轮静态文件。
3. 完成后核对 `dynamic_*/rs_real_report.json` 中的数据充分性、惯量正定性和独立验证集误差。确认 `$FIT` 指向本轮 URDF，并核对同名 NPZ。旧文件不会自动被替换。再采新一轮要另选文件名。

**加载本轮结果**　14、15 用 `--identified-urdf` 显式指定案例 13 的单文件扩展 URDF。它已含重力、偏置和本轮拟合的动力学项，不要再叠加 `--identified-npz`。终端应显示 `rs-fused` 及文件摘要前 12 位。只使用静态文件时显示 `rs-static`。案例 11、12 的 `default.urdf` 不会自动应用到 14、15。

核对[试机前确认](#试机前确认)的两个绝对起点、首段和回零区间。以下两步分别执行，第一步退出并检查记录后再考虑第二步。`--real` 没有额外的输入确认。

```bash
"$PY" example/14_tcp_point_orbit.py --arm rs --real --identified-urdf "$FIT" --mode circle --radius .02 --loops 1 --speed 10
```

```bash
"$PY" example/15_cartesian_square_lin.py --arm rs --real --identified-urdf "$FIT" --width .06 --height .04 --speed 10
```

## RS 转场与停角

本仓库 14、15 使用 RS MIT 和默认重力补偿时，启动行会显示 `RS J1 低速阻尼 · 按实测到位确认（0.16 s）`。自动或手动加载调参文件时使用与模型配套的增益和补偿。未加载时沿用原有电机 Kp、Kd。J1 的附加阻尼按实际使用的增益计算。

- 参考 [PolicyIK 的 RS 跟踪](https://github.com/LAN-GER/Rebot-PolicyIK/blob/5d43b156328d4e504aeb4203e2f04c60736853de/rebot_policyik_sdk/rs_tracking.py) 和[到位确认](https://github.com/LAN-GER/Rebot-PolicyIK/blob/5d43b156328d4e504aeb4203e2f04c60736853de/rebot_policyik_sdk/motion.py)，J1 在低速和换向时减小运动积分，接近目标时根据编码器和目标的相对速度抑制过冲。附加阻尼按当前参考姿态下模型的 J1 转动惯量和已有驱动阻尼估算，平滑限幅至 ±0.5 N·m。J1 积分在运动中按 ±0.6 N·m、停止修正中按 ±1.0 N·m 控制，重新运动时平滑释放。原有总力矩保护继续生效。
- 每段参考走完即可检查反馈。进入到位窗口就固定积分并累计稳定时间，离开窗口会重新修正。某轴仍超差时，已接近目标的轴暂停积分。关节、末端位置、姿态和速度的进入条件仍为 0.2°、2 mm、0.8° 和 0.025 rad/s，持续 0.16 s，沿用已有 1.2 倍滞回。原始反馈继续用于关节限位、速度异常、碰撞和通信保护。
- 每段结束显示 `到位等待约 … s`，从参考走完算到完成确认。0.16 s 是确认窗口，实际等待还取决于收敛情况。未达标时即使超过 2.2 s 也不会自行进入下一段，程序仍会保持力矩。不要在等待时接触机械臂。默认不设段超时，需事先准备独立支撑。
- 案例 15 在本次接管后保留已检查的整轮轨迹，角点确认后直接提交下一段。要求当前静止参考与预演起点一致，换起点或改变回零目标、速度时重新规划。主线程在到位确认期间先处理本段大部分日志，伺服线程继续核对反馈。保留原定时和完整直线，不做切角。状态中的 `reused_paths` 统计复用段数，完整两面单轮含回零通常为 11。
- RS MIT 回零参考 [PolicyIK 的停车确认](https://github.com/LAN-GER/Rebot-PolicyIK/blob/5d43b156328d4e504aeb4203e2f04c60736853de/rebot_policyik_sdk/motion.py)和[回零复核](https://github.com/LAN-GER/Rebot-PolicyIK/blob/5d43b156328d4e504aeb4203e2f04c60736853de/rebot_policyik_sdk/controller.py)，单独看关节零位与速度。J2、J3 默认指令仍内收 0.005 rad，其他轴为零。参考走完后，六轴实测角相对零位均须在 ±0.01 rad 内，滤波速度均不超过 0.025 rad/s，连续稳定 0.20 s 后再复核最新反馈。超出窗口或控制周期过长会重新计时。画图的 2 mm、0.8° 和关节误差要求只用于画图到位，回零期间仍记录 TCP 误差。

## 先选机型并预演

在仓库根目录执行。创建独立的 `.venv-b601` 环境请见[安装步骤](b601_motion_zh.md#1-从源码运行)。按设备铭牌选 `rs` 或 `dm`，不要同时运行两个控制程序。

| 机型 | 参数 | 本仓库配置 | 新案例默认模式和频率 |
| --- | --- | --- | --- |
| B601-RS | `--arm rs` | [can0](../config/rebotarm_rs.yaml) | MIT，250 Hz |
| B601-DM | `--arm dm` | [/dev/ttyACM0](../config/rebotarm_dm.yaml) | POS_VEL，200 Hz |

`--arm` 只影响本次运行。用 `--config 文件路径` 替代 `--arm` 可指定本仓库格式的设备 YAML。自动加载本机参数时沿用调参频率，否则按机型或设备 YAML 选择频率。`--rate` 可指定本次频率，使用调参文件时须与文件一致。DM 用 `--control-mode mit` 才有外部力矩前馈。不要为了复现别人的曲线随意切换硬件模式或套用其他机械臂的辨识参数。

```bash
cd ~/reBotArm_control_py
PY=.venv-b601/bin/python
ARM=rs   # B601-DM 改为 ARM=dm
"$PY" example/14_tcp_point_orbit.py --arm "$ARM" --sim --mode circle --radius .02 --loops 1 --speed 10
"$PY" example/15_cartesian_square_lin.py --arm "$ARM" --sim --width .06 --height .04 --speed 10
```

`--sim` 用内存驱动和 MuJoCo 模拟接管、运动、到位、回零及退出，终端输出各段结果。省略 `--sim` 和 `--real` 或写 `--check-only` 只做规划，无需 MuJoCo。离线默认六轴零位，可用 `--start-deg J1 J2 J3 J4 J5 J6` 填入已有的关节角读数，单位为度。真机始终从实时反馈接管。`--speed 10` 表示关节规划峰速为每秒 10 度，图形尺寸参数均用米。

## 试机前确认

1. 按 [RS 说明](https://wiki.seeedstudio.com/rebot_arm_b601_rs_pinocchio_meshcat/) 或 [DM 说明](https://wiki.seeedstudio.com/rebot_arm_b601_dm_pinocchio_meshcat/) 完成相应机型的安装、通信、零位和驱动模式核对。已有正确标定时，无需为运行图形再次写零位。新案例不会写零位。
2. 固定底座，按空载原装夹爪核对工具和线缆，准备独立防坠支撑及硬件急停。人离开整个扫掠范围，检查从当前姿态到起点、画图、回零的全部空间。模型只检查自身和基座地面，无法识别现场桌沿、支架、线缆或人员。
3. **图形尺寸仅指到达起点后的动作。** 14 先去基座坐标 `(300, 0, 300) mm`，姿态 RPY 为 `(0, 25, 0)°`。15 的小矩形先去 `(300, 30, 380) mm`，姿态为 `(0, 0, 0)°`。两次接近都是关节点到点运动，不能据 20 mm 半径推断整个手臂只会活动 20 mm。

## 真机逐项测试

**下面命令会直接连接、使能、按反馈预演并自动运动，没有二次确认。** 沿用上面已核对的 `PY` 和 `ARM`，每次只运行一条。两条命令都按本页开头的规则选择参数。

先测 14。末端保持姿态，从圆心用半圈平滑展开，绕半径 20 mm 的完整圆一周，再用半圈回到圆心。观察圈内是否一顿一顿、换向是否抖动，回到中心后能否稳定停住。

```bash
"$PY" example/14_tcp_point_orbit.py --arm "$ARM" --real --mode circle --radius .02 --loops 1 --speed 10
```

核对首次动作、回零、控制台和日志后再测 15。正面 YZ 平面宽 60 mm、高 40 mm，方向依次为 −Y、−Z、+Y、+Z。每条边用 `move_linear_pose()`，到角点等待反馈稳定后再走下一条。检查四条边是否直、是否在角点过冲、末点是否回到第一角。

```bash
"$PY" example/15_cartesian_square_lin.py --arm "$ARM" --real --width .06 --height .04 --speed 10
```

正常完成会按 SDK 的零位容差停靠，然后失能、断开。RS MIT 真机画图时按一次 Ctrl+C 会取消后续段并尝试回零。回零中再次中断或未确认时，只有保持检查通过才会显示 `q` 重试、`disable` 失能菜单，详见[取消、回零与保持](b601_calibration_zh.md#取消回零与保持)。`--no-home` 始终跳过回零。DM、非 MIT、启动与预演阶段中断沿用原退出流程。画图规划失败、画图等待超时或控制故障时不追加回零动作。SDK 原有温度保护可独立接管。**失能后可能下落。Ctrl+C 不能代替硬件急停。** 发生异常时按现场急停规程处理，确认支撑和设备状态。若日志提示 `link4` 与 `link2` 等连杆相交，先复核机型、零位与实际姿态。接管按 SDK 原有反馈范围和碰撞几何判断，未添加 0.001 rad 的拒绝启动规则。

## 本仓库的更多图形动作

以下均为离线命令。14 默认 `circle`，15 保留原来 `--side .16` 的正方形，`--width` 和 `--height` 可以分别覆盖边长。两例都默认仅正面 `front`。`--planes front base` 按顺序运行正面 YZ、水平 XY 两个平面。**15 的水平面默认 Z 只有 80 mm，夹爪朝下**，尤其需要确认工具、支架和台面净空。14 的水平圆仍使用其圆心 Z。

```bash
# 固定 TCP，手腕做圆锥、俯仰、偏航和滚转
"$PY" example/14_tcp_point_orbit.py --arm "$ARM" --check-only --mode pivot --tilt-deg 8 --roll-deg 12 --loops 1 --speed 20

# 完整组合，先定尖，再画两个平面的圆
"$PY" example/14_tcp_point_orbit.py --arm "$ARM" --check-only --policyik-full

# PolicyIK 原尺寸，正面和水平各画一个正方形
"$PY" example/15_cartesian_square_lin.py --arm "$ARM" --check-only --policyik-full
```

`--loops` 是单段连续圈数，`--cycles` 是整套重复轮数，默认一轮，0 表示一直运行到中断。`--timeout` 可指定每段等待秒数，回零单独按规划时长预留时间。14 可用 `--point` 和 `--center-rpy-deg` 改圆心和基准姿态。15 可用 `--front-center`、`--base-center` 和对应的 `--front-rpy-deg`、`--base-rpy-deg` 修改平面中心及姿态。先用同一组参数预演。

## 日志与判读

真机默认写 `logs/b601_shapes/`，控制台打印具体文件名。新版本还会在结束或捕获到启动失败后写同名 `.status.json`，记录执行阶段、退出原因、参数及所选模型摘要。进程被强制终止时可能没有状态文件。仿真用 `--log-csv 文件路径` 才写 CSV。显式路径需使用新文件名，已有日志不会被覆盖。在仓库根目录运行下列命令可逐轮生成 PNG，工具只读取文件。

```bash
"$PY" tools/plot_b601_shapes.py logs/b601_shapes/*.csv --out logs/b601_shapes/plots
```

- `shape_mm` 是三维几何偏差。圆只统计完整圆周，排除进出圆周的两段过渡。矩形取到当前有限线段的距离，定尖取到固定点的距离。前往起点和回零单独标记。
- `tracking_mm` 是同一时刻反馈与参考的 TCP 距离，`rotation_deg` 是姿态角误差。即使图形很圆，整体滞后也会有跟踪误差。终端 RMS 统计参考仍在运动的样本。
- 记录约 100 Hz，含 `q_ref_*`、`q_meas_*`、`dq_*`、`tau_*`、采样所在周期 `period_s` 和反馈年龄 `age_ms`。单位为 rad、rad/s、N·m、s、ms。`arrival_speed_rad_s`、`joint_error_rad`、`arrival_dwell_s` 和 `trim_frozen` 用来核对到位条件。采样不会额外轮询总线。仿真另存 `sim_q_*`、`sim_*_mm` 和 `sim_clipped`。
- J1 可对照 `j1_ff_nm`（修正前前馈）、`j1_trim_nm`（积分）、`j1_damping_nm`（附加阻尼）、`j1_mit_tau_nm`（限幅后发给驱动的力矩字段）和 `tau_1`（驱动反馈）。MIT 力矩字段不含电机内部位置和速度控制产生的力矩。`j1_error_rate_rad_s` 是目标角减编码器角的滤波变化率，`j1_damping_gain_nm_s_rad` 是低速附加阻尼的增益。状态文件中 `rs_feedback_hold` 标明是否使用实测到位修正。
- 反馈坐标由编码器和模型正运动学推算，无法独立测量工具偏置、关节柔性或底座误差。绝对精度需外部测量。遇到异常，保留命令、机型、终端报错和对应 CSV。

### 本机离线基线

从六轴零位开始，用上述 `--speed 10` 小图形参数，空载、标称模型，延迟一帧，约 100 Hz 日志。表内偏差为反馈 FK 的最大几何偏差。仿真时间包括去起点及回零，实际设备、负载、摩擦、通信与起始姿态都会影响结果。

| 配置 | 画圆 | 矩形 |
| --- | --- | --- |
| RS MIT，250 Hz | 0.87 mm，36.8 s | 0.21 mm，36.2 s |
| DM POS_VEL，200 Hz | 1.21 mm，33.6 s | 0.27 mm，32.3 s |

本地 `artifacts/b601/shapes/first/` 内的 `rs-mit.mp4`、`dm-posvel.mp4` 是按 MuJoCo 关节状态渲染的等速回放，`plots/` 为反馈 FK 曲线，`traces/` 为原始日志。结果仅用于比较，不能作为现场准入或精度承诺。
