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

完整使用说明请参考官方 Wiki：

- **DM 版本（达妙电机）**: [https://wiki.seeedstudio.com/cn/rebot_arm_b601_dm_pinocchio_meshcat/](https://wiki.seeedstudio.com/cn/rebot_arm_b601_dm_pinocchio_meshcat/)
- **RS 版本（灵足电机）**: [https://wiki.seeedstudio.com/cn/rebot_arm_b601_rs_pinocchio_meshcat/](https://wiki.seeedstudio.com/cn/rebot_arm_b601_rs_pinocchio_meshcat/)

## RS 和 DM 温度保护

`RebotArm.connect()` 启动温度监测，覆盖通过 SDK 操作的关节和夹爪。RS 读取状态帧温度，DM 取 MOS 和转子温度的较高值。两个硬件 YAML 的 `temperatures` 段分别配置以下阈值。

| 任一电机温度 | SDK 动作 |
| --- | --- |
| ≥ 110°C | 报警，继续当前动作 |
| ≥ 125°C | 中止普通控制，让已使能的关节从当前位置缓慢回零，到位后全部失能 |
| ≥ 140°C | 立即请求所有电机失能，包括回零途中 |

正常运行时每 0.5 秒检查一次。RS 按电机分别统计报警和回零次数，同一电机连续 3 次采样达到对应温度阈值才触发相应动作。首次达到阈值后，监测线程临时每 20 毫秒复查一次。每次读取最新状态帧，重复序号不计数，低于对应阈值或反馈缺失会清零该项计数。确认是否需要回零期间，SDK 拒绝新的使能请求。DM 仍按单帧判断。

达到 140°C 或电机报告硬件过温故障时，SDK 单帧即请求紧急失能。高温回零期间继续检查温度和位置反馈，已使能电机反馈过期或回零失败时也会请求失能。可通过 `robot.temperature_stop_reason` 查看停机原因。停机后要恢复控制，待电机冷却，再重新连接并使能。电机固件可能更早触发保护。

示例 11、12 的运动模式也使用这套保护，监测参与拖动的六个 RS 或 DM 关节。保护覆盖使能、重力补偿、拖动、阻抗控制和正常回零卸力。高温回零由 SDK 接管，期间仍监测紧急失能阈值。`--preflight` 只读检查，`--dry-run` 离线运行。

## DM 手动拖动和笛卡尔阻抗

[案例 11](example/11_dm_hand_guided_damping.py) 提供末端阻尼，[案例 12](example/12_dm_cartesian_impedance.py) 提供末端弹簧和阻尼，默认叠加六关节弹簧。两个入口直接读取 `config/rebotarm_dm.yaml`，只控制六轴，不改全局机型。以下命令分别进行离线检查和失能状态下的只读检查。

```bash
.venv/bin/python example/11_dm_hand_guided_damping.py --dry-run
.venv/bin/python example/12_dm_cartesian_impedance.py --preflight
```

DM 案例 11 纯阻尼模式会记住越界前的开关状态。越界期间保留重力补偿与限幅边界阻尼。原先为 ON 时，六轴反馈全部回到范围内的第一批即恢复限幅末端阻尼，原先为 OFF 时继续保持 OFF。越界期间可在面板点击“取消自动恢复”或输入 `off`。日志中的 `boundary` 表示越界支撑。该逻辑不会重新使能电机，也不恢复案例 12 或 `--impedance` 模式的弹簧。

DM 案例 11、12 同时检查六轴反馈。等待超过 3 ms 后主动处理接收队列，每隔 8 ms 只补查缺失或即将过期的关节。补查不限制次数，和位置复读共用 100 ms 时限。六轴都需要本批新反馈，且使用时每帧不超过 20 ms。等待时不重发运动指令。超时会报告哪些轴没有新帧、查询次数、序号增量和耗时。电机故障、意外失能和反馈 ID 错误立即处理。

退出后，`logs/*.last.csv` 保存最近 250 批拖动数据，包括末端线速度和角速度、六轴角度、差分速度、驱动器速度、前馈指令、反馈力矩、序号和帧龄。每行反馈采于发送该行指令之前。`*.feedback.txt` 记录退出原因和失能复查结果。Linux 上超时信息还会显示补查期间整个进程读取的字节数，包含其他文件描述符，不能单独据此认定收到串口帧。失能复查缺少新反馈时会提示未确认。

DM 案例 11 和案例 12 的两种模式均可直接使用[内置辨识参数](urdf/DM/identified/)，无需另行下载。参数来自一台原装空夹爪的 B601-DM，静态参数用于重力补偿，辨识惯量用于等效质量阻尼。请核对本机的零位、夹爪和负载。终端会显示实际加载路径。

模型按以下顺序选择，省略 `--params` 或只写 `--params` 都会自动选择。

1. `--params 文件路径` 显式指定的 NPZ。
2. 本机 `calibration/dm/dm_real_identified_params.npz`。
3. 仓库 `urdf/DM/identified/dm_real_identified_params.npz`。

NPZ 必须与配套的 `ReBot_Arm_DM_fixed_gripper.urdf` 同目录。本机文件缺一个或校验失败时，程序在连接电机前退出。移走本机的两个文件即可恢复内置参数。案例 11 和案例 12 的 `--hand-guided` 模式可用 `--dm-urdf` 切回原始 URDF。

实机启动会切换 MIT 模式并使能六轴。一次只运行一个案例，保持空夹爪，提供可靠支撑，留出回零路径。就绪时默认 OFF。DM 案例 11、12 在正常拖动范围内 OFF 时仅做重力补偿，ON 和 OFF 时六轴基础 Kd 均为 0。DM 案例 12 开启阻抗后仍有末端阻尼，默认叠加六轴关节弹簧和阻尼。回零阻尼独立设置。停稳后用窗口或终端输入 `on` 开启，案例 12 会在此时记录弹簧参考位姿。输入 `off` 关闭附加阻尼或阻抗。输入 `q` 或关闭调参窗口会请求回零、卸力和失能。反馈超时或故障可能直接失能，请准备好支撑。

**回零注意事项**。本机台架测试中，J3 曾在约 −1.6° 处回零超时。此时程序会直接失能，无法完成零位渐进卸力。请始终保留独立承重支撑，检查退出日志中的回零结果和六轴失能复查结果。确认失能不代表已到零位。

[DM 供电与通信只读诊断](tools/diagnostics/dm_power_link_probe.py) 可在六轴失能、机械臂有可靠支撑且静止时单独运行。该工具读取母线电压、驱动器寄存器和反馈时延，不发送使能或运动指令。不要与控制程序同时占用串口。

### DM 案例 12 的两种启动方式

**默认隔离台架，禁止手拖。** 每轴关节刚度 3.0 N·m/rad，关节阻尼 0.10 N·m·s/rad，附加力矩限幅 5.0 N·m。阻尼模式为 `mass`，阻尼比 0.6。台架需要调参面板和有效的辨识模型。以下命令只做离线检查。

```bash
.venv/bin/python example/12_dm_cartesian_impedance.py --dry-run
```

无参数启动时，确认独立防坠、急停就绪，人员撤离且回零路径清空后，在终端输入 `BENCH`。其他输入取消启动。显式传入 `--isolated-bench` 即确认使用隔离工装。启动强制阻抗 OFF，六轴仍会使能并补偿重力。仅在阻抗 ON 时允许每轴附加力矩达到 5.0 N·m。越界阻尼、J2 近零位额外制动和回零前缓停仍以 1.50 N·m 为上限。重力补偿单独叠加，总指令仍检查 URDF 力矩限值。

**普通手拖请指定 `--hand-guided`。** 每轴关节刚度 2.5 N·m/rad，关节阻尼 0.08 N·m·s/rad，附加力矩限幅初始 0.80 N·m，最高 1.50 N·m。以下命令只做离线检查。

```bash
.venv/bin/python example/12_dm_cartesian_impedance.py --hand-guided --dry-run
```

## 当前 RS 模型

当前 RS URDF 使用实测质量和质心。模型总质量为 6.5503 kg，每侧夹爪手指为 55.9 g，滑动行程各为 0–50 mm。 [URDF 源文件](urdf/RS/urdf/ReBot_Arm_RS.urdf)

## 笛卡尔阻尼

`RebotArmEndPose` 在 MIT 模式下可选用笛卡尔阻尼，适用于 `move_to_ik` 和 `move_to_traj`。默认关闭。启用时传入 `cartesian_damping=[dx, dy, dz, drx, dry, drz]` 和 `cartesian_damping_torque_limit`。

- 六个增益依次作用于沿基座坐标轴的三个平移自由度和绕这三个轴的旋转自由度，参考点为末端帧原点。平移增益的单位为 N·s/m，旋转增益为 N·m·s/rad。
- 控制器用关节位置反馈差分估算末端速度，以 `τ_d = -JᵀD(Jq̇)` 计算附加关节力矩。阻尼作用于实际运动，包括沿目标轨迹的运动。
- `cartesian_damping_torque_limit` 的单位为 N·m。任一关节的阻尼力矩达到上限时，统一缩放整组阻尼力矩，再与重力补偿相加。

### RS 手动拖动和弹簧回位示例

两个入口使用 RS 空夹爪辨识模型和 motorbridge 0.6.1。默认 CAN 接口为 `can0`，可用 `--channel` 指定。可直接启动，无需先运行预检。可选的 `--preflight` 只读取约 1 秒的反馈并显示角度峰峰值和重力前馈，不使能电机。请在现场终端托稳手臂、留出回零空间，选择其中一个案例运行。

调参窗口每次启动默认显示英文。点击右上角的“中文”切换到中文，点击“English”切回英文。切换语言会保留正在编辑的参数和阻尼模式，不会提交参数或改变控制状态。终端提示仍为中文。

**两个案例就绪后默认 OFF，电机已使能，保留重力补偿和 J3/J4 基础阻尼。** 停稳后点击“应用参数”可以预设参数，控制仍保持 OFF。点击“开启阻尼”或“开启阻抗”后才施加相应的附加力矩。关闭窗口或点击“回零并退出”会请求回零。两个案例默认打开调参窗口。加 `--no-ui` 可仅在终端使用 `on`、`off` 和 `q`。如希望就绪后直接开启附加控制，可加 `--start-on`。

**示例 11 · 手动拖动**。先体验带基础阻尼的重力补偿，停稳后点击“开启阻尼”。沿同一方向慢推、快推、停住，对比阻力变化。窗口可调六个方向的阻尼和每个关节的附加力矩限幅，显示末端线速度、角速度、实际阻尼增益和限幅状态。限幅默认 0.25 N·m，窗口最高 1.50 N·m，可用 `--torque-limit` 降低可调上限。

```bash
.venv/bin/python example/11_rs_hand_guided_damping.py
```

**示例 12 · 弹簧回位**。拖到希望回位的位置，停稳后点击“开启阻抗”，记录此时的末端位姿。轻推末端后撤去推力，在窗口观察位置偏差、姿态偏差和力矩限幅。默认使用末端等效质量阻尼，阻尼比 0.8，平移刚度为 55/50/55 N/m，旋转刚度为每轴 3 N·m/rad。附加力矩限幅从每关节 1.50 N·m 启动。

```bash
.venv/bin/python example/12_rs_cartesian_impedance.py
```

示例 12 开启阻抗时默认叠加六关节回拉。阻抗 ON 且停稳后可点击 UI 的“关闭六轴关节弹簧”或“开启六轴关节弹簧”，沿用同一参考，关节回拉力矩在 1 秒内平滑切换。也可用 `--no-joint-impedance` 启动纯末端阻抗。可以在 UI 点击“标记松手”，或在终端输入 `release`，之后在 CSV 中对比回程。两个案例都支持 `--dry-run` 离线检查配置，拖动中输入 `q` 请求回零退出。

### RS 重力补偿手动拖动

手动拖动模式对 joint2、joint3 的零位反馈各留 0.2° 容差，启动目标下限为 0°。在现场 Linux 终端运行。先支撑好机械臂，确认退出或失能时能承接重量。

```bash
.venv/bin/python example/11_rs_hand_guided_damping.py --no-ui
```

**案例 11、12 的启动与交接**。两个入口都用 1 秒渐入重力补偿。J3、J4 的基础速度增益分别为 1.0 和 1.5，目标速度为零，拖动 ON 和 OFF 均保留。UI 的限幅仅作用于上位机计算的附加力矩，不能限制驱动器内部的速度反馈项。旧命令的 `--startup-damping` 仍可用于案例 11，不再叠加额外的短时阻尼。

重力补偿满额、位置保持释放后，至少观察 0.75 秒。J3、J4 最近约 0.25 秒内的角度峰峰值均不超过 0.2°、当前差分速度均不超过 0.03 rad/s 才交接。若 2 秒后仍未停稳，或启动期间 J3 相对使能后偏移达到 3°、最近约 0.25 秒净位移达到 1.25°，程序尝试保持触发时的实测姿态，不自动恢复拖动。输入 `q` 或关闭窗口会请求停稳后回零。反馈、温度或跟踪故障可能导致失能。上述阈值只用于启动，不判定运动来源，也不替代独立防坠和急停。发现自行运动时应暂停实机测试。

**启动记录**。案例 11 退出后保存 `logs/rs_cartesian_damping_startup_*.csv`，案例 12 在阻抗日志旁另存 `startup_<原文件名>`。记录包括启动、交接（`handover`）和交接后最初约 4 秒，启动暂停时改记保持阶段最初约 4 秒。对照 J3 和 J4 的 `speed_rad_s`、`gravity_nm`、`command_ff_nm`、`feedback_nm`、`feedback_age_s`、`feedback_sequence` 与 Kp、Kd。速度由角度差分计算。驱动反馈采于本行指令发出前，不能直接用同一行反馈减前馈推断重力误差。

看到“手动拖动已就绪”后，停稳并输入 `on` 回车开启阻尼。握住末端手柄沿同一方向慢慢移动，再稍微加快，最后停住。终端每半秒显示末端线速度、角速度、这段时间内的关节峰值速度和当前最大的附加关节阻尼指令。默认平移阻尼为每轴 8 N·s/m，旋转阻尼为每轴 0.5 N·m·s/rad，附加阻尼力矩上限为 0.25 N·m。达到限幅后，继续加速的阻力增幅会减小。

拖动时六轴 MIT 位置增益为零，J3 和 J4 保留电机速度阻尼，六轴持续施加模型重力补偿。为抑制静止时的编码器噪声，平移和旋转阻尼分别设有 0.004 m/s 和 0.025 rad/s 的速度死区。停稳后可输入 `off` 或 `on` 再回车，在相同姿态比较手感。摩擦、负载和重力模型误差仍会影响手感，手臂可能下沉，请保持支撑。阻尼 ON 时，快速拖动会继续计算重力补偿和限幅后的阻尼。电机故障、反馈无效或过期、重力前馈自身超限时，程序中止并尝试失能。

正常退出前请清空回零路径，并在零位准备好支撑。输入 `q` 回车或按一次 Ctrl+C，程序会从当前实测姿态恢复位置保持，带重力补偿沿五次平滑轨迹将六轴移至已标定的 0°。六轴实测误差都在 0.5° 内持续 0.5 秒后，终端提示托稳或放上支架。程序继续保持零位 3 秒，再用 2 秒将重力前馈、位置增益和速度增益逐步降至零，随后失能。卸力时若检测到任一轴偏离零位超过 0.5° 或速度超过 0.03 rad/s，会在保护范围内渐增支撑，等重新停稳 3 秒后再卸力。回零或卸力途中再次按 Ctrl+C 会中止并尝试失能。

拖动期间，关节首次跨过角度边界、读数非有限或位移超过该轴在采样间隔内的可能行程时，程序在原有 100 ms 反馈期限内向该关节重新请求一次位置。复读恢复到可信的范围内读数时，继续沿用原弹簧点和开关状态，速度和力矩使用复读值。复读确认越界时进入“越界支撑”，继续读六轴反馈并施加重力补偿和限幅阻尼，同时撤去弹簧。复读仍不可信或超时时走反馈故障退出流程。阻抗 CSV 的 `position_recheck_joints` 记录该周期复读的关节。托稳并带回拖动范围后，程序保持重力补偿；停稳后输入 `on` 可在当前位置重新开启。阻抗 CSV 的 `boundary_support=1` 表示该样本处于越界支撑。输入 `q` 或在拖动中按一次 Ctrl+C 后，程序等待各轴越界量均在 0.5° 内、速度均在 0.03 rad/s 内并持续 0.2 秒，再沿原轨迹回零。等待时请托稳、留出回零路径；再次 Ctrl+C 会中止并尝试失能。驱动与反馈故障保护、启动和自动回零的限位仍然生效。终端输入断开、拖动日志写入失败或总前馈超限但重力前馈本身有效时，也会启动回零流程。

### RS 笛卡尔阻抗

在现场终端启动示例 12，停稳后输入 `on` 开启阻抗。

```bash
.venv/bin/python example/12_rs_cartesian_impedance.py --no-ui
```

请托稳手臂直至就绪。示例 12 在重力渐入期间以使能后的实测姿态建立关节保持，再用 0.5 秒撤去位置增益，保留 J3、J4 基础速度阻尼。完成启动观察后才允许拖动。

开启阻抗时记录手柄的实测位置和朝向。阻抗 ON 后，握住手柄，缓慢移开一小段并停住，偏离参考位置或朝向时仍有恢复力。回到参考位姿并停稳时，弹簧和阻尼指令都趋近零。示例 12 默认平移刚度为 55/50/55 N/m，旋转刚度为每轴 3 N·m/rad，可用 `--stiffness KX KY KZ KRX KRY KRZ` 调整。阻尼沿用 `--gains`。六轴增益均按基座方向表达，参考点为工具原点。弹簧与阻尼叠加并映射到关节后共同受 `--torque-limit` 限制（RS 案例 12 默认 1.50 N·m），最后再叠加重力补偿。

**比较松手后的回位**。示例 12 默认使用等效质量阻尼。阻抗 ON 且停稳时，在终端输入 `mass` 或 `fixed` 并回车，即可在同一参考位姿、刚度和力矩上限下切换。两次沿相同方向移开相近的距离和角度，撤去手上的推力并保持可随时托住。有同伴操作终端时，可让其在每次松手时输入 `release` 回车，在 CSV 对应行标记 `release_mark=1`。按 `damping_mode` 分组，对比松手 2 秒后的位置和姿态误差、过冲以及是否持续限幅。`off` 后再 `on` 会重设弹簧点。

`--damping-mode mass` 可直接以等效质量模式启动。`mass` 使用当前动力学模型和锁住夹爪的六轴质量矩阵，按基座六个方向分别估算等效质量（旋转方向为等效转动惯量），按 `D_i = 2 ζ √(K_i m_i)` 计算阻尼。示例 12 默认 `--damping-ratio 0.8`，每个方向的增益最多为对应 `--gains` 的两倍。CSV 的 `damping_x` 至 `damping_rz` 记录该采样使用的末端阻尼增益。速度落入死区后，两种模式的末端阻尼力矩都为零。可用 `--no-joint-impedance` 对比只开末端弹簧时的静态回拉效果。

阻抗 ON 时，附加力矩饱和后优先保留一部分旋转弹簧与阻尼指令（每轴最多占上限的一半），其余空间用于逼近完整阻抗指令。大幅平移时，位置回拉可能减弱。joint2 距零位下限 12° 以内时，程序逐步削弱向下限的附加力矩，并按接近速度提供反向阻尼。该减速与其他附加力矩共用每轴限幅；越过实测下限后切换到越界支撑。CSV 中的 `joint2_brake_delta_nm` 为减速前后的指令差值。

每次阻抗试验会将拖动期间的采样保存至 `logs/rs_cartesian_impedance_*.csv`。比较相同位姿下的回拉时，可查看参考位置误差 `position_error_mm`、姿态误差 `orientation_error_deg` 和各关节的附加力矩指令。观察低头时，对照夹爪前向轴相对基座水平面的仰角 `tool_elevation_deg` 与参考仰角 `ref_tool_elevation_deg`；实测仰角下降表示夹爪前端向下转。日志还记录各轴实测角度 `q_joint*_rad` 和模型计算的重力前馈指令 `gravity_joint*_nm`。`at_limit=1` 表示该样本的最大附加关节力矩达到限幅。在阻抗拖动阶段，单轴位置回包最多等待 30 ms，六轴整批读取和采样间隔的上限均为 100 ms。程序退出时，同名 `.exit.txt` 会记录所处阶段及结束原因。

静止时输入 `off` 回车关闭附加阻抗并保留基础阻尼；移到另一姿态并停稳后输入 `on`，当前位置和朝向成为新参考。使用时准备好支撑，为回零留出空间。`q` 或第一次 Ctrl+C 沿用手动拖动模式的回零退出流程。

### RS 末端与六关节阻抗

在连接机械臂的 Linux 图形桌面，打开交互终端运行下面的命令，即可边拖动边查看偏差、速度、力矩和限幅状态。

```bash
.venv/bin/python example/12_rs_cartesian_impedance.py --joint-impedance
```

调参窗口使用 Python 的 Tkinter。在 OFF 或 ON 状态下停稳后，编辑各轴末端刚度和固定阻尼、`mass` 阻尼比或六关节共用的刚度和阻尼，再点击“应用参数”。可以同时选择 `fixed` 或 `mass`。窗口显示控制器确认的模式和实际增益。OFF 时直接保存本次会话的设定，ON 时增益用 1 秒过渡，沿用同一弹簧点。默认各轴刚度、阻尼和关节增益最多可调到默认值的两倍，阻尼比最多为 2；若启动参数更高，相应上限取启动值。窗口内的“附加力矩限幅”作用于每个关节的附加力矩，启动时为 1.50 N·m，窗口允许设置大于零且最高 1.50 N·m。若用 `--torque-limit` 指定更低的 UI 最高值，启动限幅也取该值。ON 时停稳并点击“应用参数”后，调低在本控制周期生效，调高在 1 秒内渐变。实时显示和 CSV 的 `torque_limit_nm` 使用当时的生效值，回零前缓停也沿用最后生效的上限。末端阻抗模式 `--impedance` 也可使用此窗口。

松手时点击“标记松手”，CSV 会记录标记和当时生效的参数。关闭窗口或点击“回零并退出”会请求现有回零流程。请托稳并留出回零空间，最终退出结果见终端及同名 `.exit.txt`。

```bash
.venv/bin/python example/12_rs_cartesian_impedance.py --joint-impedance --no-ui
```

`--joint-impedance` 在末端阻抗上叠加 joint1 至 joint6 各自的关节弹簧和阻尼。每轴刚度为 2 N·m/rad，阻尼为 0.08 N·m·s/rad。开启阻抗时记录六轴实测角度作为参考，零位附近的参考角取指令限位内的值。保持托住机械臂，轻推肘部或腕部后停住，可以感受朝参考角度的回拉。

末端与关节的附加力矩相加后统一限幅，每轴默认上限为 1.50 N·m，再叠加重力补偿。停稳后输入 `off` 同时关闭两种阻抗，重新输入 `on` 同时记录新的末端位姿和关节参考角。`logs/rs_cartesian_impedance_joint_*.csv` 中的 `task_joint*_nm` 记录限幅后的合计附加力矩。

### RS 辨识模型与重力补偿

示例 11 和 12 未设置本机模型时从 [ReBot_Arm_RS_121.urdf](urdf/RS/identified/ReBot_Arm_RS_121.urdf) 加载 B601-RS 空夹爪的 121 姿态重力参数、六轴偏置和惯量。默认文件缺失或校验失败时，程序在连接 CAN 前退出，不会自动切换到 NPZ。2026 年 12 月 15 日使用 [hopcan 原脚本](https://github.com/hopcan/Static-Parameter-Identification/tree/ca54cb27a7b0c9f457eae353d1c3b11a05abd41e) 对原 100 个姿态和 J3 漂移区域补采的 12 个姿态做双向平均，再加入 9 个双向采集完整的折叠姿态，通过 robust_wls 重新拟合。参数保存在 `urdf/RS/identified/`，运行时无需原始日志或 hopcan 仓库。更换机械臂、工具或负载后要重新评估补偿效果。

| 启动参数 | 重力前馈 |
|---|---|
| 不指定模型（默认） | 优先加载 `calibration/rs/default.urdf`，未设置时加载内置 `ReBot_Arm_RS_121.urdf` |
| `--gravity-model static-121` | `rs_static_121.npz`，112 个原姿态加 9 个折叠姿态，含偏置 |
| `--gravity-model static` | `rs_static_112.npz`，112 姿态带偏置版 |
| `--gravity-model static-no-offset` | `rs_static_112_no_offset.npz`，独立拟合的无偏置版本 |
| `--urdf FILE.urdf` | 直接加载示例 13 导出的单文件扩展 URDF，包含重力、偏置及惯量 |
| `--params calibration/rs` | 使用示例 13 融合文件中的重力和惯量 |
| `--gravity-npz calibration/rs_gravity.npz` | 仅本次运行使用示例 13 或 Hopcan 导出的 RS 实机静态参数 |
| `--gravity-model dynamics` | 原有 `joint_dynamics.yaml` 配套的动力学模型重力项 |

案例 11 对比重力补偿时，先按下方命令启动 121 版，保持笛卡尔阻尼 OFF。正常回零退出并确认失能后，另一次启动时加 `--gravity-model static` 选择 112 版。UI 的阻尼开关不会切换重力模型。

```bash
cd ~/reBotArm_control_py
.venv/bin/python example/11_rs_hand_guided_damping.py
```

如需只读预检，可在对应命令末尾加 `--preflight`。启动、拖动、正常回零和卸力共用选定的重力模型。停稳后输入 `off` 关闭附加阻尼或阻抗，重力前馈继续生效。所有静态参数均不叠加摩擦前馈。示例 12 的阻抗 CSV 在 `gravity_model` 列记录所选版本。可在不连接 CAN 的情况下比较零位力矩。

```bash
.venv/bin/python example/11_rs_hand_guided_damping.py --dry-run
.venv/bin/python example/12_rs_cartesian_impedance.py --gravity-model static-no-offset --dry-run
.venv/bin/python example/12_rs_cartesian_impedance.py --gravity-model dynamics --dry-run
```

各选项均沿用本地关节限位和工具帧。`--urdf` 和 `--params` 从指定文件加载惯量。默认使用 [rebot-dynamics-id 固定夹爪动力学参数](https://github.com/pioneer-yolo-12/rebot-dynamics-id/tree/50fda2f058c8c3f3d53c931daa6e83d718d00906/robots/rebot_rs) 的质量矩阵和转子惯量，供等效质量阻尼使用。加载器核对六轴关节顺序、轴向、安装位姿和工具帧。旧选项 `--identified-dynamics [YAML]` 沿用指定动力学模型的重力项，与 `--gravity-model` 互斥。

如需同时更换整套动力学模型，可在上游辨识环境中运行 `rebot-id identify --robot rebot_rs --static-data <双向静态采样.csv> --dynamic-data <动态激励.npz> --out-dir <导出目录>`。保留导出的 URDF 和 YAML 的相对路径，在本示例中传入 `--identified-dynamics <导出目录>/joint_dynamics.yaml`。本示例拖动 CSV 中的重力和附加力矩列是下发指令，拟合本机参数需要独立的力矩观测。

## 示例 13 · RS 静力学与动力学两阶段辨识

同一入口 [13_rs_gravity_identification.py](example/13_rs_gravity_identification.py) 支持以下模式。默认不运动。建议先确认机械臂为零位已校准的原装空夹爪 B601-RS。

| 参数 | 数据和结果 |
|---|---|
| `--static` 或原来的 `--collect` | 只做 121 姿态静力学辨识，输出 `calibration/rs_gravity.urdf` 和 `calibration/rs_gravity.npz` |
| `--export-urdf [NPZ]` | 离线转换已有静态或融合 NPZ。省略 NPZ 时导出内置 121 姿态重力和偏置 |
| `--dynamic` | 保留内置 121 姿态重力项和偏置，采集本机动态训练、验证数据并拟合 |
| `--dynamic --static-params calibration/rs_gravity.npz` | 使用自己已拟合的静力学参数，无需重新采静态姿态 |
| `--all` | 重新采本机 121 姿态，再锁定本轮生成的静态参数完成动力学辨识 |
| `--fit-dynamic TRAIN.npz VAL.npz` | 用已采集的 Hopcan RS 实机记录离线拟合，可指定 `--static-params` |

### 动态阶段准备

静态流程和案例 11、12 读取融合参数不需要额外仓库。动态阶段直接调用 [Hopcan 动力学原脚本](https://github.com/hopcan/Dynamic-Parameter-Identification/tree/07385b57ef650f918ce0e9456b5bb5972af559ad)，使用其中的 RS 训练和验证轨迹。首次使用动态阶段时安装可选依赖并准备指定版本的原仓库。若已有对应版本，可跳过克隆，目录不同时加 `--hopcan-dir /path/to/Dynamic-Parameter-Identification`。程序校验脚本、配置、模型和轨迹文件的哈希值。

```bash
cd ~/reBotArm_control_py
uv sync --extra identification --locked
git clone https://github.com/hopcan/Dynamic-Parameter-Identification.git ~/Dynamic-Parameter-Identification
git -C ~/Dynamic-Parameter-Identification checkout --detach 07385b57ef650f918ce0e9456b5bb5972af559ad
.venv/bin/python example/13_rs_gravity_identification.py --dynamic --dry-run
```

`--dry-run` 仅检查输入、动态轨迹连续性、关节指令范围和起止位置，无法确认现场间隙和碰撞。默认 `--speed 0.5`，只影响动态轨迹。训练和验证分别约 139 秒和 56 秒，另计回零、冷却和拟合。训练指令的 J3 最高约 172°，须在现场核对完整扫掠空间、线缆和支撑。**原脚本直接使能七轴，绕过本 SDK 的温控和运动保护。底座固定，零位承托和独立防坠就绪，工作区全程净空，人员在急停旁值守。Ctrl+C 可能继续回零。**

**实机命令选一条执行。** `--all` 的静态阶段输入一次 `START`。动态阶段另行确认，输入一次 `DYNAMIC` 后自动执行训练和验证，段间回零、失能、复查、必要时等待冷却，随后自动重新使能。中断、反馈异常或采集不完整时停止后续步骤。

```bash
# 复用内置 121 版，只采动态
.venv/bin/python example/13_rs_gravity_identification.py --dynamic

# 或者，重新采本机静态和动态
.venv/bin/python example/13_rs_gravity_identification.py --all
```

- `--all` 在会话目录的 `fit_*/rs_gravity.npz` 保留静态结果。静态中断用终端打印的 `--resume` 命令续采。静态已完成时可用 `--dynamic --static-params <该文件>` 单独重跑动态阶段。
- 动态训练与验证的 CSV、NPZ 分别保存在 `dynamic_*/train/`、`dynamic_*/val/`，报告为 `dynamic_*/rs_real_report.json`。离线拟合须明确提供同机的两组记录，程序不会自动选用上游样例数据。检查数据充分性、惯量正定性和嵌入的静态参数后导出，验证集误差不代表实际拖动效果。
- 动态阶段默认导出 `calibration/rs/ReBot_Arm_RS_identified.urdf`，同时保留 `calibration/rs/rs_real_identified_params.npz`。静态和动态拟合都可以用 `--output calibration/my_rs.urdf` 只发布一个 URDF，或指定新的 `.npz` 路径同时发布两种格式。不会覆盖已有文件。

### 在案例 11 和 12 加载单文件扩展 URDF

**设为本机默认模型**。确认辨识结果适用于当前机械臂后，复制执行案例 13 最后打印的 `install` 命令即可。以静态辨识为例，在仓库根目录运行 `install -Dm644 calibration/rs_gravity.urdf calibration/rs/default.urdf`。这会替换本机默认文件，内置文件保持不变。也可在首次辨识时直接加 `--output calibration/rs/default.urdf`。

以后直接启动案例 11、12 即可。将 `calibration/rs/default.urdf` 改名或移走即可恢复内置 121 版。命令行指定的模型优先于本机默认值。本机文件损坏时会报错退出。

以下命令离线显示当前选用的模型路径和零位力矩，不连接 CAN。如需在 `calibration/rs/` 重新导出一份，执行 `.venv/bin/python example/13_rs_gravity_identification.py --export-urdf`。

```bash
.venv/bin/python example/11_rs_hand_guided_damping.py --dry-run
.venv/bin/python example/12_rs_cartesian_impedance.py --dry-run
```

加载本机静态辨识结果时，加 `--urdf calibration/rs_gravity.urdf`。加载融合结果时，加 `--urdf calibration/rs/ReBot_Arm_RS_identified.urdf`。实机运行前按前文要求准备支撑和回程空间，选一个案例去掉 `--dry-run`。

只需复制一个 URDF 到装有 SDK 的设备。文件包含固定夹爪六轴动力学模型，无外部网格依赖。扩展节点 `<rebot_identification>` 保存独立的静态重力回归系数、偏置和校验值。静态版保留原模型惯量和转子惯量，融合版保存新辨识的动力学参数。只读标准 URDF 标签的软件无法还原独立重力项和偏置。案例 11、12 会拒绝缺失扩展或校验失败的文件。旧版融合 NPZ 仍可用 `--params calibration/rs` 或直接指定文件。

两例均只使用包内的静态重力和对应偏置补偿重力，案例 12 的 `mass` 模式从动态惯量计算等效质量阻尼。不会重复叠加旧 YAML 的转子惯量或重力。手拖与阻抗均不开启摩擦前馈、加速度或科氏力前馈。参数选择只在本次启动生效，省略后仍用内置 121 版重力及原动力学模型。

### 仅做 121 姿态静力学辨识


只适用于已校准零位、原装空夹爪的 B601-RS。随仓库提供 [Hopcan 原脚本和许可](third_party/hopcan_static/README.md)，无需另行克隆。使用与内置 121 版相同的[实机目标及分批路线](example/data/rs_static_121.csv)，采集本机的双向实测角和力矩。不会把参考机械臂的测量值混入新数据，也不会修改零点、内置参数或案例默认值。

**先预览计划**，不连接 CAN。CSV 中的角度单位为 rad，`pose_id` 1–100 为基础姿态，101–112 覆盖 J3 漂移区，113–121 覆盖折叠区。每个 `route` 独立从零位出发并返回。编号 0 是原路线上的过渡或未采用的目标，仍会经过，拟合时排除。重复编号只取第一对有效反馈。不要按 `pose_id` 排序后直接运动。

```bash
cd ~/reBotArm_control_py
.venv/bin/python example/13_rs_gravity_identification.py --dry-run
```

**实机采集会自动运动**。原脚本通过 MotorBridge 直接使能六关节和夹爪，夹爪指令为零，插值速度参数为 0.30 rad/s。它不经过案例 11、12 的 SDK 温控和运动保护。历史路线只在原机上实测过，需现场复核本机的安装方向、零位、双向预偏移、连杆与夹爪全程间隙、线缆和回程空间。固定底座，准备零位承托和独立防坠，清空工作区，保持急停有人值守。停止其他控制程序。Ctrl+C 时原脚本可能继续回零，不能用它代替硬件急停。

```bash
.venv/bin/python example/13_rs_gravity_identification.py --collect --channel can0
```

- **现场输入一次 `START` 并回车**，程序自动循环补采，直到收齐 121 组。每轮按原顺序检查 12 批路线，跳过已采齐的批次。仍有缺点的批次会完整重跑，包括原过渡点。每批结束尝试回零失能，批后复查失能和零位。**批间和轮间会自动重新使能，全程保持净空和急停值守。**
- **连续三轮没有新增有效姿态时暂停**，保留进度，不导出参数。每轮跑完所有待采批次才计数，新增任意一组有效双向反馈就清零，重复采到已有姿态不计新增。
- 每批启动前检查七轴失能、无故障、静止且接近零位（±5°）。若温度达到 60°C，保持失能，每 10 秒复查，降至 60°C 以下且所有检查通过后自动继续。等待超过 10 分钟、反馈异常或手动中断时停止本轮。启动温度检查不提供运行中的温度保护。
- 日志位于 `logs/rs_gravity_identification/<会话目录>/`。暂停或中途停止后，用终端打印的 `--resume` 命令在同一台、相同配置的机械臂上续采。续采有待采目标时也只需确认一次，连续无新增轮数从零开始。只复用已完成且校验通过的批次，重跑仍有缺点的整批原路线。查看 `missing.txt` 了解缺少的目标。不会把漏点直接串成新轨迹。
- 收齐 121 对共 242 条反馈后，使用 Hopcan `robust_wls` 拟合带偏置的静态重力项，默认导出 `calibration/rs_gravity.urdf` 和 `calibration/rs_gravity.npz`。已存在时用 `--output calibration/rs_gravity_v2.npz` 另存。会话目录的 `fit_*/comparison.csv` 对比内置版和本机版在本次训练集上的力矩 RMSE，不能据此推断悬停或动态跟踪效果。
- 已有同一台 RS 的 Hopcan 双向实机 CSV 时，可单独离线拟合。该入口按所给数据的实际姿态数计算，方向须依次为 −1、+1，双向角差小于 0.06 rad，回归矩阵须满秩。案例 11、12 的控制日志不能用于此处。

```bash
.venv/bin/python example/13_rs_gravity_identification.py --fit /path/to/merged.csv --output calibration/rs_refit.npz
```

**加载自己的参数**。已有兼容的 Hopcan RS 静态 NPZ 可以直接指定文件路径。以下命令只检查加载和零位力矩。确认型号、负载和参数来源，准备好支撑与回程空间后，选一条去掉 `--dry-run` 启动实机。

```bash
.venv/bin/python example/11_rs_hand_guided_damping.py --gravity-npz calibration/rs_gravity.npz --dry-run
.venv/bin/python example/12_rs_cartesian_impedance.py --gravity-npz calibration/rs_gravity.npz --dry-run
```

`--urdf`、`--params`、`--gravity-npz`、`--gravity-model` 和 `--identified-dynamics` 五选一。自定义参数在连接 CAN 前校验，加载失败会报错退出。终端显示路径，日志以参数类型和文件 SHA256 前 12 位标识。省略这些选项则使用本机默认模型，未设置时使用内置 121 姿态 URDF。使用 `--gravity-npz` 时只替换静态重力项，按文件使用偏置，不加静摩擦前馈，案例 12 等效质量阻尼继续使用原动力学模型。
