# B601 齿槽标定、MIT 调参与已测参数复用

已有参数可以[直接运行案例 7、8、9、10、11、12](#案例-789101112-共用本机参数)或[复测案例 15](#用现有参数复测案例-15)。重新采集请看[从头采集并复测 15](#从头采集并复测-15)和[取消、回零与保持](#取消回零与保持)。

下文以 **B601-RS、原装空夹爪、250 Hz** 为例。动态训练路线已排除曾发生自碰的第 4 段及两侧过渡。每台手臂的辨识和调参结果保存在本地 `calibration/` 下，不随 Git 分发。

## 案例 7、8、9、10、11、12 共用本机参数

在 `calibration/rs/interactive.yaml` 中选择同一次采集的模型和增益文件。RS MIT 模式下，案例 14 绕圈和 15 画矩形也默认读取这份配置。相对路径以配置所在目录为准。下例假设采集时选择了输出前缀 `calibration/rs/rs_run01`。

```yaml
identified_urdf: rs_run01.ripple.urdf
mit_profile: rs_run01.ripple.mit.yaml
```

重新辨识后可一起更新这两行。程序按配置选取文件，不按日期猜测。DM 和未选本机参数的案例 7、8 沿用各自原有默认值。已指定的文件缺失、机型或摘要不匹配时，在连接设备前报错。案例 7、8 也可显式传入另一对文件，仅传 `--identified-urdf` 时使用硬件配置的增益。

RS 六轴 MIT 模式下，案例 9、10、11、12 即使没有做过本机辨识也能请求回零。没有 `interactive.yaml` 时先找 `calibration/rs/default.urdf`，再用内置 `ReBot_Arm_RS_121.urdf`，两种情况都用硬件配置的增益。11、12 显式指定其他模型时也使用硬件增益。

**下表中的命令直接使能真机，每次只运行一个。** 仅做离线检查时，在案例 7 或 8 的命令末尾加 `--check-only 0.3 0 0.4`，案例 9、10 加 `--check-only`，案例 11、12 加 `--dry-run`。请确认设备、零位和负载未变，急停可用，工作区和回零路径净空。

| 案例 | 启动命令 | 操作 |
|---|---|---|
| 7 点到点 IK | `uv run python example/7_arm_ik_control.py` | 输入 `x y z [roll pitch yaw]` |
| 8 笛卡尔轨迹 | `uv run python example/8_arm_traj_control.py` | 输入 `x y z [roll pitch yaw [duration]]`，默认 2 秒 |
| 9 重力补偿 | `uv run python example/9_gravity_compensation.py` | `tau` 查看六轴重力前馈，`hold` 保持当前姿态，`guide` 恢复拖动 |
| 10 速度锁止 | `uv run python example/10_gravity_compensation_lock.py` | 推动时跟随，停稳后锁住，`state` 查看锁止状态和当前力矩 |
| 11 笛卡尔阻尼 | `uv run python example/11_rs_hand_guided_damping.py` | 就绪后可在手拖中输入 `on` 或 `off` 切换阻尼 |
| 12 笛卡尔阻抗 | `uv run python example/12_rs_cartesian_impedance.py` | 从 OFF 切到 ON 时记录当下姿态，先 `off` 再 `on` 可重新设点 |

案例 7、8 省略姿态时保持实测朝向。输入 `state` 或 `end_state` 查看反馈。辨识参数用于执行阶段，正逆解和路径检查仍使用官方几何。不可达或沿途无解的目标仍会给出失败原因。

在案例 7、8 中，六个零表示笛卡尔位置和姿态全为零。请用 `q` 或 Ctrl+C 请求关节回零。使用本机配对的 RS 控制器会先取消当前和排队的动作，按实测姿态保持，再按原轨迹控制器的回零规则返回。上一条目标被拒绝后仍可请求回零。退出记录在 `logs/b601_shapes/*-ik7.home.json` 和 `*-traj8.home.json`，`previous_error` 保存前一条错误，`home_confirmed` 单独记录回零结果。

案例 3、4 在 RS 上仍分别用 MIT 和 POS_VEL 直接控制关节，手动输入的单位是度。`q`、Ctrl+C 或终端输入结束会触发六轴回零，夹爪保持退出时的开度。案例 3 仅在接管回零时加上标称模型重力前馈。案例 4 全程使用位置速度模式。退出记录在 `logs/b601_shapes/*-mit3.home.json` 和 `*-posvel4.home.json`。这两个入口的 DM 配置保持原有退出方式。

案例 9 启动前请按 [Seeed 拖动说明](https://wiki.seeedstudio.com/rebot_arm_b601_rs_policyik/)托稳空载机械臂，拖动时持续支撑并避开夹点。看到 `PolicyIK 重力补偿` 时，程序按最新实测姿态接管，0.5 秒过渡至 Kp 15、Kd 0.1。拖动参考和重力按 100 Hz 更新，MIT 发送和反馈检查沿用这组参数的 250 Hz。保持和回零使用调参后的各轴增益，腕部 Kd 按电机协议下发。整个拖动会话只用辨识重力和偏置做前馈。配置了单轴测试、非 MIT 模式或使用 DM 时，案例 9 使用原版 `basic`，案例 10 使用原版 `velocity_lock`。这两种模式都可用 `q` 或 Ctrl+C 退出。

案例 10 复用案例 9 的辨识重力、接管增益和回零流程。拖动时仍按 `config/rebotarm_rs.yaml` 的 `velocity_lock` 配置执行。当前设置为 0.5 秒过渡到 Kp 8、Kd 1，250 Hz 发送，100 Hz 更新重力和锁止目标。用实测关节位置差分估计末端速度，线速度超过 0.04 m/s 或角速度超过 0.08 rad/s 时进入 `FOLLOW`。两者分别低于 0.02 m/s 和 0.04 rad/s 持续 0.15 秒后，在当前位置重新 `LOCKED`。仅锁止时累积位置修正，退出时切回调参后的保持增益和纯重力前馈。

RS 案例 9、10 在拖动模式下按六轴实测角度接管。使能前后都不会仅因实测角度超出模型反馈范围而退出。若接管时仍越界，从第一帧起六轴位置增益为零，只保留重力支撑和阻尼。启动时的模型碰撞检查、刚性保持和自动回零检查仍然生效。

手动拖动过程中，遇到单次速度异常或编码器位置跳变，案例 9、10 等待该轴的新反馈复核，期间沿用上次可信姿态的重力。关节超出模型反馈范围或模型报接触时，六轴位置增益降为零，保留重力和阻尼。确认反馈与姿态恢复后，从当前姿态继续柔顺拖动。发生实际接触或异常运动时请按设备规程急停，不要继续推压。新帧复核仍异常、反馈过期或驱动故障可能直接失能。

RS 案例 11、12 使能前后读取位置寄存器完成接管。启动渐入、手拖和正常回零共用六轴流式反馈。目标为每 4 ms 发送一组六轴 MIT 指令（250 Hz），每 10 ms 读取新状态并更新重力（100 Hz）。手拖时在同一次更新中按各轴编码器时间差计算速度，沿用原有笛卡尔阻尼、阻抗和 J3/J4 基础阻尼。两次更新之间重复发送已算好的指令。回零时每个发送周期都推进位置参考。11、12 使用配套的 250 Hz 调参文件，手拖期间六轴 MIT 位置增益为零。

手拖期间，终端和面板均可直接开关阻尼或阻抗。关节越过模型反馈边界时，面板单独显示关节编号。程序抑制该轴继续向外的附加力矩，保留向内的回拉力矩和其他轴的控制。开关和弹簧点不随边界变化。案例 12 的 `impedance_on` 与 `boundary_support` 可同时为 1。

退出后终端打印拖动阶段的实测频率。案例 11、12 的 `.home.json` 内，`stream.phases` 按 `startup`、`drag`、`home` 和发生时的 `recovery` 分段。每段分别记录 `send`（六轴成功发送）、`feedback`（六轴有效更新）和 `gravity`（重力计算）的次数、平均频率 `mean_hz` 和最大间隔 `max_gap_ms`。每项少于两次时平均频率为空。阻抗 CSV 按新反馈写一行，不能用 CSV 行数推算发送频率。`stream.mode_events` 保存最近 128 条记录，`source` 区分初始状态、面板、终端和反馈边界变化，`enabled` 是开关状态，`boundary_axes` 是触发边界保护的关节，`q_deg` 是同时刻的六轴实测角度。

### 手拖补偿和日志

案例 11、12 只用 `interactive.yaml` 选中的配套文件开启手拖补偿。单独指定其他模型、只安装 `default.urdf` 或使用内置模型时，沿用原来的重力和任务控制。启动时查看终端所列的 URDF、调参文件及补偿项。对应倍率为零的轴不施加该项补偿。

- **案例 11** 在阻尼 ON 时按实测关节角计算齿槽力矩，使用 URDF 的各次谐波和 MIT 文件的 `ripple_scale`、`ripple_lead_s`。保留笛卡尔阻尼，不补偿摩擦。
- **案例 12** 在阻抗 ON 时使用相同的齿槽补偿。关节朝弹簧点运动、弹簧和阻尼合力矩仍指向回弹方向时，再按实测速度、URDF 的 `fc`、`fv` 和 MIT 文件的 `friction_scale` 补偿滑动摩擦。静止时摩擦项为零，齿槽项仍随位置生效。无需输入 `release` 才能回弹。

两项补偿和重力共用每批六轴反馈，补偿单独平滑速度，原阻尼沿用各轴编码器差分速度。开启后用 0.1 秒渐入。每轴先保留原阻尼或阻抗，再在已有附加力矩限幅内叠加补偿。越界轴停用两项补偿。OFF、启动、回零时两项均关闭。

**案例 12 的回弹调整**仅在选用配套参数且阻抗 ON 时生效，共用原有附加力矩限幅。

- 默认 `mass` 模式按各轴速度增加平移和关节阻尼。朝参考位置回弹时，参与阻尼计算的平移速度 0.20 m/s、关节速度 1 rad/s 分别对应快速回弹阻尼增量的一半。越过参考位置后，这部分增量随偏离距离逐渐减小。旋转阻尼沿用原计算方式。`fixed` 模式保持固定阻尼。面板中的“最大附加阻尼”显示当前六个关节阻尼增量中的最大值。
- **斜向回弹**时，若末端水平接近弹簧点并向上运动，`mass` 模式会根据水平距离、接近速度和上升速度增加 Z 向阻尼。控制器还从同一次惯量计算中取出 `J_xyz M⁻¹ J_xyzᵀ` 的 Z 行，估算当前水平弹簧和阻尼合力造成的向上加速度。只有估计向上时才再增加制动。两项均随上升或水平接近的停止而归零，Z 向阻尼总增益仍不超过面板固定增益的两倍。
- **力矩分配**沿用原有附加力矩上限。只有合成请求超出额度、且 Z 向合力确实在制动时，才从已有制动力中优先保留一部分。姿态项仍最多预留上限的一半，斜向制动项最多预留四分之一。剩余请求按统一比例分配，不重复叠加阻尼。
- 两种模式都在 J3、J4 参考角附近加强关节弹簧。附加回拉的设计峰值取该轴的 `fc × friction_scale`，方向指向参考角，误差为零时回拉归零。持续拉住不会累积力矩。关闭六轴关节弹簧后，附加关节回拉和关节阻尼也随之退出，末端阻抗仍生效。
- **J3 低速摩擦**只在 `mass` 模式且关节弹簧开启时做额外修正。只有 J3 正朝参考角运动，且原摩擦补偿允许助力时，才会增加补偿。低速增量最多为 J3 的 `fc × friction_scale` 的 30%，仍受当前回拉力矩和剩余力矩额度约束。30% 是根据案例 14 的低速摩擦峰记录选取的算法系数。调参文件只保存摩擦倍率，运行时不扫描历史日志。随着速度升高，增量按 0.12 rad/s 的速度尺度平滑衰减，接近静止时也归零。
- **J3、J4 到位**时，`mass` 模式同时看末端偏差和各自的角差。两轴的角差可能互相抵消，使末端已接近目标。只要某轴的弹簧力矩相对该轴的摩擦仍较大，就减小齿槽同向时的回拉削减，并在该轴向参考角移动时减少额外制动。接近参考角并减速时，逐步减弱滑动助力，保留低速制动。静止时滑动助力和制动均为零，齿槽补偿仍按实测角度计算。没有延时加力、积分或重设弹簧点。

低速过渡参考 [Trossen Arm 的分轴摩擦模型](https://github.com/TrossenRobotics/trossen_arm/blob/main/docs/getting_started/configuration.rst#L245-L283)，水平与垂直方向的耦合计算参考 [robosuite 的操作空间矩阵](https://github.com/ARISE-Initiative/robosuite/blob/master/robosuite/utils/control_utils.py#L44-L83)，力矩分配参考 [TSID 的任务权重和执行器约束](https://github.com/stack-of-tasks/tsid/blob/devel/exercizes/tsid_manipulator.py#L40-L64)。本例复用本机的辨识参数和现有矩阵运算，不依赖这些项目。

配套参数生效时，两个案例的 `.home.json` 在 `guidance_compensation` 中记录启用项及各轴补偿峰值。案例 12 的 `spring_trim_peak_nm_j3_j4` 是 J3、J4 附加回拉的设计峰值。CSV 各列的含义如下。

| 案例 12 的 CSV 列 | 含义 |
| --- | --- |
| `damping_x/y/z`、`return_damping_x/y/z` | 平移阻尼总增益及其中的回弹增量，单位 N·s/m |
| `diagonal_damping_z` | 斜拉回程的 Z 向阻尼增量，已计入 `return_damping_z` 和 `damping_z` |
| `diagonal_brake_z_n` | 该增量对应的 Z 向制动力，负值表示向下。单位 N，记录的是映射到关节和限幅之前的指令 |
| `xy_lift_m_s2` | 斜向上升回弹时，水平合力引起的向上加速度估计值，单位 m/s²，不含其他力矩贡献 |
| `coupled_brake_z_n` | 上述耦合引起的额外制动力，已计入 `diagonal_brake_z_n`，单位 N |
| `joint_damping`、`return_damping_joint*` | 关节弹簧的基础阻尼增益和各轴附加增益，两者相加为上位机该轴的关节阻尼增益，单位 N·m·s/rad |
| `spring_trim_joint3_nm`、`spring_trim_joint4_nm` | 限幅前 J3、J4 调整后的附加回拉力矩 |
| `trim_relief_joint3_nm`、`trim_relief_joint4_nm` | 同向时从附加回拉中扣除的带符号力矩，与 `spring_trim_joint*_nm` 相加可还原调整前的附加回拉 |
| `settle_brake_joint3_nm`、`settle_brake_joint4_nm` | 限幅前的低速制动力矩，已计入 `return_damping_joint*` 对应的阻尼力矩 |
| `slow_friction_delta_joint3_nm`、`slow_friction_delta_joint4_nm` | 分配力矩余量后的低速摩擦修正，已计入对应的 `friction_joint*_nm`。与运动同向表示增强助力，反向表示减弱助力 |
| `ripple_joint*_nm`、`friction_joint*_nm` | 分配力矩余量后、J2 近零位减速前的齿槽和摩擦分项 |
| `task_joint*_nm` | 包含回弹调整、补偿及制动修正的附加力矩，与 `gravity_joint*_nm` 相加即为总前馈 |

比较回弹时，尽量在松手的同时点击“标记松手”或输入 `release`。它只写入 `release_mark=1`，不触发控制或重设弹簧点。对齐各次记录后可比较首次越过参考位置的幅度、两秒后的误差及停稳后的波动。

### RS 案例 9～12 回零

**请提前备好零位承托，确认后会直接失能。** 拖动停稳并清空回程后，输入 `q` 或按一次 Ctrl+C 请求回零。终端输入断开也会请求回零。RS 案例 9～12 先按实测姿态保持，再沿关节五次曲线直接返回 J1～J6 的 0°，J2、J3 不加偏置。参考速度上限 45°/s，这组参数的回零 MIT 目标发送频率为 250 Hz。

出发前不预检整条回零路径。每次推进前，程序检查从实测位置和上一参考位置到下一目标的短段，同一步内重复的姿态只计算一次。若模型检测到碰撞，程序不会发送这一步，也不会自动绕行，回零可能在途中暂停。终端和退出记录的 `home.issue` 会给出发生模型接触的两个部件。模型无法代替现场净空检查。

首组六轴零位指令全部发送成功后开始计时。只有一组反馈中六轴各自的采样时间都晚于发完时刻、最晚一轴不超过 0.5 秒，且各轴都在 ±1° 内，才确认回零。0.5 秒和 ±1° 均含边界。无需额外的速度判定或持续停稳时间。

回零记录中，`home.feedback_window_s` 给出最后检查的一组反馈里，最早和最晚采样相对首组零位指令发完的秒数。`home.zero_wait_s` 记录从发完首组零位指令到最后一组指令写完的时间，可能包含处理延迟。`home.rate_hz` 是设定频率，`home.mean_send_hz` 是根据首末两组六轴指令写完的时间和发送组数计算的平均频率。它不代表反馈更新频率或电机内部控制频率。

案例 11、12 在六轴使能和反馈均确认后，若在启动渐入期间收到 Ctrl+C，会完成渐入或启动暂停的稳定交接，跳过拖动并尝试回零。画图案例 14、15 在真机接管后的轨迹预演期间也响应 Ctrl+C。显式指定 `--no-home` 时仍跳过回零。

回零期间再次按 Ctrl+C 或未确认到位时，如果控制和反馈正常，按提示在回程清空后输入 `q` 重试，或在可靠承托后输入 `disable` 失能。故障和温控仍由原保护流程处理。Ctrl+C 不能代替硬件急停。

案例 9、10 退出后分别写入 `logs/b601_gravity/*-guide9.json`、`logs/b601_gravity/*-guide10.json`，案例 11、12 在输出文件旁写入同名 `.home.json`。查看 `home_confirmed` 和 `home` 下的 `zero_sent`、`measured_rad`、`zero_wait_s` 可区分零位指令、实际读数和等待时间。`home_issue` 记录最近一次未确认的原因，重试成功后仍会保留。案例 9、10 还记录最近 32 次支撑状态变化。案例 10 的 `velocity_lock` 中，`send` 和 `update` 分别统计拖动时的发送频率和锁止更新频率，`events` 保留最近 64 次状态变化及当时的速度、关节角。离线检查不写会话记录。

## 用现有参数复测案例 15

同一终端先执行离线检查。案例 15 默认加载上节选定的配套参数，检查从零位出发的进场、正面与水平面两组方形、转场和回零。没有 `interactive.yaml` 时沿用标称动力学和硬件增益。

```bash
cd ~/reBotArm_control_py
PY=.venv-b601/bin/python
"$PY" example/15_cartesian_square_lin.py --arm rs --policyik-full --check-only
```

使用上面示例中的 250 Hz 融合辨识与调参文件时，确认启动信息显示 `B601-RS MIT 250 Hz`、`rs-fused`、两份文件的摘要和六轴 Kp/Kd。请与自己的标定记录核对。若看到 `动力学采用标称模型`，说明本次没有加载辨识参数。

**真机命令会立即使能并自动运动。** 确认是同一台机械臂，零位、夹爪和负载未变，其他控制程序已退出。按[试机前确认](b601_shapes_zh.md#试机前确认)和 [Seeed 操作说明](https://wiki.seeedstudio.com/rebot_arm_b601_rs_policyik/)检查固定、急停、独立防坠、桌面、线缆、肘腕扫掠空间和回零承托。水平面绘制时夹爪朝下，TCP 高度只有 **80 mm**。离线路径检查不能确认现场净空。人手离开工作区，不能用手托着运动中的机械臂。

现场条件满足后，单独执行以下一条。

```bash
"$PY" example/15_cartesian_square_lin.py --arm rs --policyik-full --real
```

正常结束时终端显示 `完成，控制器已退出。`。确认设备静止、失能后，查看 `logs/b601_shapes/` 同名 CSV 和 `.status.json`。正常状态为 `result = completed`、`reason = null`，末段为 `HOME`。状态文件还包括模型与调参摘要、实际生效的参数 `tuned_mit`、各轴错相标记 `ripple_muted`。CSV 中 `friction_nm_*`、`ripple_nm_*`、`host_kd_nm_*`、`ripple_guard_*` 分别为摩擦前馈、齿槽前馈、主机附加阻尼和相位保护比例。

完整的定尖、摆动及两面画圆沿用本仓库原有的 `14_tcp_point_orbit.py`。该文件对应 PolicyIK 的案例 12。先检查，确认同一套设备状态和空间后再将末尾的 `--check-only` 改为 `--real`。

```bash
"$PY" example/14_tcp_point_orbit.py --arm rs --policyik-full --check-only
```

## 从头采集并复测 15

以下命令用于本机 B601-RS、原装空夹爪、`can0`。所有输出都使用新前缀，旧参数保留。再次重采时更换 `FIT`。分步执行，每步先看退出结果，不要把真机命令串起来。

**四项重采分三次启动。** `--all` 只包含前两项。第三、四项分别由本仓库的齿槽和调参程序采集。案例 15 仅用于复测。

前两项均使用 [Hopcan 统一仓库 b7fda9b](https://github.com/hopcan/Parameter-Identification/tree/b7fda9b10dbfb496b41e1b132d32cc1034b23375) 的 RS 六轴固定夹爪模型和 MIT 采集配置。静态脚本随本仓库提供，动态脚本从 `~/hopcan-b601` 读取。[静态计划](../third_party/hopcan_static/results/hardware_rs/rs_hw_static_plan.csv) 使用 Hopcan 原始 100 点。转场及回零插值峰速 0.40 rad/s，最后接近目标最高 0.30 rad/s。失能前 Hopcan 驱动另有原有的约 3 秒收尾指令，RS 的 J3、J4 目标分别为 +0.30、+0.10 rad。路线和采集增益已改变，请新建会话，旧会话不能续接。原有 `interactive.yaml` 和调参文件不参与这两项采集。

| 顺序 | 本轮采集内容 | 数据来源与去向 |
|---|---|---|
| 1 | 静态重力辨识 | 新采 100 个双向姿态，生成会话内的 `fit_*/rs_gravity.npz` |
| 2 | 动态辨识 | 锁定第 1 项的静态结果，新采训练和验证，输出 `$FIT.npz` 和 `$FIT.urdf` |
| 3 | 六轴齿槽标定 | 读取第 2 项的 `$FIT.urdf`，新采双向扫动，输出 `$FIT.ripple.urdf` |
| 4 | MIT 自动调参 | 读取第 3 项的 `$FIT.ripple.urdf`，重做摩擦、齿槽补偿及适用关节的增益试探，输出 `$FIT.ripple.mit.yaml` |

从头开始时不传 `--resume`、`--static-params`、`--refit` 或旧的 `--mit-profile`。第 4 项不加 `--skip-friction` 和 `--skip-gains`。新一轮的增益试探关节以当前模型的 2B 列表为准。

### 1. 在本仓库检查全套辨识路线

```bash
cd ~/reBotArm_control_py
PY=.venv-b601/bin/python
FIT=calibration/rs/rs_run01
"$PY" example/13_rs_gravity_identification.py --all --channel can0 --speed 1.0 --output "$FIT.npz" --dry-run
```

这一步不接设备。确认显示 Hopcan 原版静态 100 个姿态、训练 **3082 点 / 61.62 s**、验证 **1390 点 / 27.78 s**。动态段使用原采样间隔。旧版训练中 33–46 秒之间的第 4 段及两侧过渡已去掉。保留 1、2、3、5、6 段，通过第 2 段中心衔接至第 5 段。统一仓库的当前默认训练计划已是 3082 点。旧的 3482 点轨迹仅用于历史记录离线处理。

动态预览还会对相邻指令间的关节插值做离散碰撞检查。2026-12-30 旧版 1.0 倍速记录中，编码器反馈对应的 113 帧存在模型重叠，全部在删除范围内。两轮历史记录共涉及夹爪座和连杆的四对网格。新版训练和验证的指令点上，这四对网格中的最小间距均约 100.8 mm，新增衔接段约 152.5 mm。这些数值只描述特定网格对的模型距离。负载、实际跟踪偏差、线缆、桌面和现场障碍需要另行核实。

### 2. 采集新静态和动态数据

**续采时沿用原会话。** 仅在机械臂、零位、夹爪及负载配置均未改变时，使用上次终端打印的 `--resume` 命令。补齐静态数据、完成动态训练和验证、导出 NPZ 和 URDF 后流程停止。第 3、4 项及案例 15 需单独运行。

按[现场条件](b601_shapes_zh.md#rs-从头采集和试机)和 [Seeed 操作说明](https://wiki.seeedstudio.com/rebot_arm_b601_rs_policyik/)确认固定、零位、独立承托、硬件急停和全程净空。动态段 J3 最大约 172°。**Hopcan 采集器直接控电机，不经过本 SDK 的运动与连续温度保护。批间失能或冷却后可能自动再使能。** 如需从头采集，换用新的 `FIT` 前缀后运行下方交互命令。正在续采时不要另开此命令。

```bash
"$PY" example/13_rs_gravity_identification.py --all --channel can0 --speed 1.0 --output "$FIT.npz"
```

交互模式下，输入 `START` 开始静态采集。静态完成并复核现场后，输入 `DYNAMIC` 采训练、验证两段。1.0 倍只用于动态阶段。中断时原采集器可能继续尝试回零，不提供下面的保持菜单。程序不继续下一批。静态阶段中断用它打印的同机续采命令。静态完成后可用本轮打印的动态采集命令重试，避免重采静态。检查会话目录内的 `dynamic_*/rs_real_report.json` 和新生成的 `$FIT.npz`、`$FIT.urdf`，确认数据有效。

#### 静态批次显示 finish，下一步却找不到 URDF

`finish` 表示当前采集器走到收尾。静态只用 Hopcan 原版 100 组双向姿态，共 200 条记录。以 `已采 100/100` 为准。漏点时保存进度并暂停，续采会重跑原来的 100 点，仅补齐缺少的记录。使用 `--all` 时，要等动态辨识完成才会导出融合 URDF。

如果采集程序正常退出且数据完整，但批后静止复查失败，程序保留校验过的双向样本并暂停后续动作。`samples_only.json` 单独记录初次复查失败和原始文件摘要，不等于回零成功。复查报错会列出未停稳的轴，J7 是夹爪。先按现场规程检查支撑、夹爪、零位和设备状态。不要手工创建 `complete`，也不要用旧模型代替本轮输出。

自动模式检查失败或采集中断时会退出，排查后使用原会话的同机续采命令。自动采集的动态段会在当前会话保存 `auto_train.json`、`auto_val.json`。续采时校验通道、速度、本轮静态模型、指令、日志与实测数据，训练和验证必须配对。已核验完整的段无需重新运动。中断的半段不会用于拟合。

**只查失能反馈时，不必输入 `START`。** 停止其他控制程序，确认机械臂已可靠承托、处于失能状态，人员离开工作区后单独运行下列命令。它会连接 CAN，临时开启再关闭七轴主动上报，不使能、不发运动指令、不改零点，也不写入采集会话。请勿与采集程序同时运行。

```bash
.venv-b601/bin/python example/13_rs_gravity_identification.py --check-disabled --channel can0
```

每轴显示 10 组反馈的末次有符号角度和峰峰值。七轴均须失能、反馈有效、无故障，波动小于 0.25°。取消了统一的 ±5° 到零判断。J7 读数是电机角度，不能直接换算成两指间距，采集器仍会发夹爪零位指令。启动前应确认机械臂在正常起始姿态、夹爪空载且接近闭合。改变标定或机械配置后请勿复用旧数据。

交互模式下可给打印的续采命令追加 `--dry-run` 离线查看进度。每批启动前会检查实测六轴姿态到首个预偏移点或动态起点之间的模型碰撞。该检查无法覆盖现场障碍、线缆和实机跟踪偏差。

### 3. 逐项采集齿槽、调参和画方形

先用本步的 `--check-only` 核对新模型和路径。**加 `--real` 会立即使能并自动运动。** 确认现场条件后单独执行对应的真机命令。确认本步正常退出且输出文件可用，再做下一步。

#### 第 3 项　六轴齿槽标定

默认 6°/s，输出 `$FIT.ripple.urdf`。案例 13 记录电机原始速度，正扫取正速度、反扫取负速度，再做双向拟合。按 `--joints` 指定的顺序逐轴采集，重复的关节只采一次。中途退出后，缺少完整正反扫的关节需要重采。

```bash
"$PY" example/13_ripple_calibrate.py --arm rs --identified-urdf "$FIT.urdf" --check-only
```

第 3 项真机采集

```bash
"$PY" example/13_ripple_calibrate.py --arm rs --identified-urdf "$FIT.urdf" --real
```

#### 第 4 项　摩擦、齿槽和 MIT 增益调参

输出与新 URDF 绑定的 `$FIT.ripple.mit.yaml`。只有案例 14 的调参试探会检查单帧速度、力矩幅值和相邻帧力矩变化。速度绝对值超过 `max(25°/s, 2.8 × 本段扫速)` 时中止。报错显示的是电机反馈值。两个案例均保留 SDK 的关节、驱动速度、力矩指令、碰撞、温度和反馈检查。

```bash
"$PY" example/14_mit_autotune.py --arm rs --identified-urdf "$FIT.ripple.urdf" --check-only
```

第 4 项真机采集

```bash
"$PY" example/14_mit_autotune.py --arm rs --identified-urdf "$FIT.ripple.urdf" --real
```

#### 案例 15 复测

用这一轮配对的两个文件跑两面 160 mm 方形。水平面 TCP 高度 80 mm，确认夹爪、桌面和转场净空。

```bash
"$PY" example/15_cartesian_square_lin.py --arm rs --policyik-full \
  --identified-urdf "$FIT.ripple.urdf" --mit-profile "$FIT.ripple.mit.yaml" --check-only
```

案例 15 复测时，核对本轮模型和调参摘要、现场净空后再把最后的 `--check-only` 换成 `--real`。要让今后的绕圈、画矩形和案例 7～12 默认使用这组新参数，请同时更新 `interactive.yaml` 中的两个文件名。

## 取消、回零与保持

本仓库的 RS MIT 齿槽标定、MIT 调参、画圆和画方形采用相同的退出流程。完整流程中的 Hopcan 静态、动态辨识见第 2 步。

- **任务中按一次 Ctrl+C**。取消剩余动作，由伺服线程用新反馈检查当前姿态、保持路径和一周期速度投影。确认保持写入、速度稳定后重新规划回零。调参中断先恢复进入该次采集时的参数。取消会记录为 `interrupted`，即使已回零也不发布半轮参数。
- **回零时再按 Ctrl+C，或回零未确认**。只有反馈正常且保持通过检查，才显示有力保持提示。电机仍在出力。人员保持在工作区外，确认路径已清空后输入 `q` 回车重试。只有已经可靠承托且菜单明确提供该选项时才输入 `disable` 失能。无终端或输入无效时不会自行重试。现场须有人值守。
- **急停、断联、碰撞、发送失败或温度保护**。不追加图形或回零轨迹，温控仍由原保护接管。失能后可能下落。**Ctrl+C 是取消指令，不能替代硬件急停。** 图形的 `--no-home` 仍跳过回零。
- 正常完成时检查 `result = completed`、`home_confirmed = true` 和终端退出信息。主动取消时分开看 `result` 与 `home_confirmed`。后者只说明关节回零是否得到反馈确认，驱动失能情况仍要在现场确认。`home_attempts` 记录尝试次数，`home_issue` 保留最近的回零问题。

## 本机文件和参数

导入完成后检查生成的 `*.policyik.urdf` 和 `*.policyik.mit.yaml`。要让示例自动使用这对文件，请将两者路径写入[本机配置](#案例-789101112-共用本机参数)。

- `--policyik-full` 只选择动作。手动指定已有参数时，将 `--identified-urdf` 和 `--mit-profile` 一起传入。只指定 URDF 时使用硬件增益。模型和调参文件通过完整 SHA-256 绑定，不需要 `--identified-npz`。
- 本仓库负责硬件连接、轨迹规划、到位修正、保护与断开。调参文件只包含案例 13、14 相关参数和匹配信息。总线配置、夹爪设置、全局积分策略沿用本仓库。主机按参考速度和反馈帧年龄补偿齿槽相位，接管时在 0.10 秒内平滑引入齿槽项。原有力矩保护继续生效。
- 完成最后一帧主臂和夹爪写入后，控制器才通知等待方到位。正常退出时等待正在写入的保持帧结束再断开。写入失败、温度保护、Ctrl+C 或外部停止仍会记录异常。控制异常时案例不会再发回零动作。**失能后有下落风险，Ctrl+C 不能替代独立急停。**

## 已经跑过其他本地 PolicyIK 标定

只需导入一次。请将下面的路径替换为原始辨识文件和对应的 PolicyIK 配置路径。导入程序全程离线，无真机模式。它读取 YAML 相对路径 `calibration_dir` 中唯一的 URDF，核对六轴顺序、电机、ID、频率和基础辨识内容。它忽略新增的齿槽标签与相应的校验值差异，保留原模型所有字节。运行时无需原仓库。

```bash
cd ~/reBotArm_control_py
PY=.venv-b601/bin/python
FIT=calibration/rs/rs_run01
SRC=../Rebot-PolicyIK/config/rebotarm_rs.yaml
"$PY" example/import_policyik_calibration.py --source-config "$SRC" --identified-urdf "$FIT.urdf"
```

另存时加 `--apply`。默认以 `$FIT.policyik` 为前缀。相同内容可重复核对，已有不同内容时换用 `--output-prefix`。更换设备、零点、负载或夹爪后需复核适用性。文件匹配本身无法证明机械状态未变化。

## 以后需要重新采集时

| 脚本 | 输入 | 产物 |
| --- | --- | --- |
| [13_rs_gravity_identification.py](../example/13_rs_gravity_identification.py) | 原始静态和动态记录 | [融合辨识文件](b601_shapes_zh.md#rs-从头采集和试机) |
| [13_ripple_calibrate.py](../example/13_ripple_calibrate.py) | 本机原始融合 URDF | `*.ripple.urdf` |
| [14_mit_autotune.py](../example/14_mit_autotune.py) | 含谐波的 URDF | `*.ripple.mit.yaml` |
| [15_cartesian_square_lin.py](../example/15_cartesian_square_lin.py) | 同一对 URDF、YAML | 两面方形轨迹、CSV 和状态文件 |

### 只继续调参

下面以前一节导入的 `rs_run01.policyik` 为例，无需重做静态、动态或齿槽采集。以下命令只检查后续流程。仅在确实需要重新测量、已核对全部扫动空间时，单独把 `--check-only` 改为 `--real`。新结果默认另存为 `$P.retuned.mit.yaml`，仍与 `$P.urdf` 配套。

```bash
P=calibration/rs/rs_run01.policyik
"$PY" example/14_mit_autotune.py --arm rs --identified-urdf "$P.urdf" \
  --mit-profile "$P.mit.yaml" --check-only
```

- `--joints 1 3` 只处理 J1、J3。未选轴保留输入配置。只复核摩擦和齿槽用 `--skip-gains`，只寻优 Kp/Kd 用 `--skip-friction`。
- 阶段 1 只计算 24 个代表姿态上的等效惯量和力臂。融合辨识模型已经计入转子贡献。只读初值用 `--offline-only`。配合 `--apply` 可单独输出 `*.initial.mit.yaml`，所选轴需全部具备可用的离线估算。离线初值没有经过实机寻优。
- 阶段 2A 在进场前关闭所选轴的齿槽补偿和提前量，按轴采集 15°/s 基线。根据实测响应按 0.25、0.50、0.75、1.00 分档试探。按谐波求倍率，按轴估计 0 至 5 ms 提前量。弱响应或错相时停止升档。再用 6°/s 慢扫和中速记录估计摩擦。没有明显齿槽项时，采用 6 与 20°/s 双速复核。
- 阶段 2B 比较可用基线、惯量初值、联动 Kp/Kd 候选及单独 Kd 候选。用编码器残差、跟踪滞后及高频颤振评分。当前增益可比较时，改善超过 5% 才替换。J1～J3 默认 8 与 15°/s，J5 可用时为 12 与 28°/s。其他轴为中速。`--single-speed` 仅比较中速，`--from-current` 只从可用的当前值出发。
- 对上表这套模型，六轴均可进入 2A。J1 当前阻尼高于估算窗口，2B 从 105/8 开始比较。J5 的初始增益没有符合窗口的舍入阻尼，J6 的等效惯量低于估算下限，2B 保留这两轴原值。`--from-current` 会同时跳过 J1。这些规则用于后续调参，直接跑案例 15 仍使用表中六轴参数。

### 从现有静态和动态辨识结果重新采集 13、14

第一步先检查 13。原始辨识不会被覆盖。

```bash
FIT=calibration/rs/rs_run01
"$PY" example/13_ripple_calibrate.py --arm rs --identified-urdf "$FIT.urdf" --check-only
```

13 从当前姿态进入关节基准 [0, 45, 60, 0, 0, 0]°。J2、J3 在基准两侧各扫 20°，其他轴各扫 30°，默认速度 6°/s。确认现场符合条件后，可将末尾的 `--check-only` 换为 `--real`。有效正反样本、谐波幅值、相位一致性、拟合优度与两向残差均需通过复核。任何选中轴失败时保留原文件。

第二步等待 13 正常退出，核对新模型后再检查 14。

```bash
"$PY" example/14_mit_autotune.py --arm rs --identified-urdf "$FIT.ripple.urdf" --check-only
```

核对基准、各轴幅度、速度和参与寻优的关节后，按需改用 `--real`。14 新生成的文件是 `$FIT.ripple.mit.yaml`。之后按第一节复测时把 `P` 改为 `$FIT.ripple`。

### 日志与恢复

两个新标定程序均默认离线，只有显式 `--real` 会自动使能。单独使用 `--dry-run` 不运动。**同时指定 `--real --dry-run` 仍会运动**，只跳过参数发布。

每轮真机采集单独存入 `logs/b601_calibration/`。CSV 记录反馈序号、参考与反馈时刻、位置、速度、力矩、重力项及补偿分量。拟合排除重复帧，将参考角对齐到反馈时刻。`events.jsonl` 记录试探和取舍，`status.json` 记录执行结果。只有正常回零、断开并通过回读后才发布新参数。再次写同名派生文件会备份旧版本，默认保留备份。

13 的完整双向记录可离线复算。把变量 `RUN` 指向本仓库该次 13 的日志目录，可用 `--joints` 选择已完成的关节。请勿将接触、卡滞或零点变化后的记录用于标定。

```bash
"$PY" example/13_ripple_calibrate.py --arm rs --identified-urdf "$FIT.urdf" \
  --refit "$RUN" --output "$FIT.refit.urdf"
```

程序采用本仓库控制器，参考 [Rebot-PolicyIK 13](https://github.com/LAN-GER/Rebot-PolicyIK/blob/5d43b156328d4e504aeb4203e2f04c60736853de/examples/13_ripple_calibrate.py)、[14](https://github.com/LAN-GER/Rebot-PolicyIK/blob/5d43b156328d4e504aeb4203e2f04c60736853de/examples/14_mit_autotune.py)。兼容的 B601-DM Hopcan 固定夹爪辨识文件需选择 `--arm dm --control-mode mit`，默认 200 Hz。请使用对应设备参数。
