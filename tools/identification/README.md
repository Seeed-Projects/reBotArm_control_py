# RS 和 DM 多姿态重力补偿对比

在项目根目录运行下列命令。RS 的重力前馈和[案例 11、12](../../README_zh.md#rs-辨识模型与重力补偿)共用参数文件。本工具默认使用 112 姿态带偏置版 `rs_static_112.npz`，加 `--gravity-model static-121` 可使用案例 11、12 默认的 121 姿态带偏置版。还可选 `static-no-offset` 或 `dynamics` 对比无偏置版和原动力学模型。DM 只使用自身的 URDF。原始 CSV 的 `gravity_model`、`gravity_file` 列记录所选模型和参数文件。

手动模式一次只测当前姿态。`--pose` 是记录标签，不会驱动机械臂换姿态。运行前先关闭其他控制程序，确认六轴失能，空夹爪、可靠支撑、工作区净空，现场有人能随时急停。保持支撑直到看到“已从新反馈确认六轴失能”。异常中止时请先确认实际失能状态。不要在采集中推拉或换姿态。

## 对比 J4 下俯时的 J3 偏移

下方命令只预览，不会使能电机。对照 `reach`、`wrist_up`、`wrist_down` 三行，J2、J3 目标相同，只有 J4 目标变化。预览显示模型预测的力矩，无法由此判定实机关节是否后退。

```bash
.venv/bin/python tools/identification/rs_gravity_survey.py --auto --dry-run
.venv/bin/python tools/identification/rs_gravity_survey.py --auto --dry-run --gravity-model dynamics
```

采集后用相同的 `--session` 和 `--gravity-model` 查看汇总。J3 偏移是稳定角度相对失能基线（手动）或目标（自动）的有符号差值，J4 稳态是稳定片段的角度中位数。要判断 J4 停住后 J3 是否仍在移动，应对照原始 CSV 中两轴的 `sample_s`、`position_rad` 和 `velocity_fd_rad_s`。自动采集有位置保持，结果与自由拖动的表现可能不同。

新记录按模型分目录保存。RS 查看旧版汇总时使用 `--gravity-model dynamics`。如果对应模型目录中还没有汇总，原动力学模型和 DM 会读取旧版目录。

## 手动模式首轮采集

选择与本机对应的入口，下面的命令用于已经支撑在接近零位的手臂。离线核对配置时，把 `--gravity` 换成 `--dry-run`。

**RS** 使用 112 姿态带偏置模型，记录滤波 Iq。

```bash
cd ~/reBotArm_control_py
.venv/bin/python tools/identification/rs_gravity_survey.py --channel can0 --pose near_zero --gravity
```

**DM** 使用当前 DM URDF，电流列留空。

```bash
cd ~/reBotArm_control_py
.venv/bin/python tools/identification/dm_gravity_survey.py --channel /dev/ttyACM0 --pose near_zero --gravity
```

流程沿用[静态力矩诊断](../diagnostics/README.md)的保护和采样，先采集失能基线 2 秒，再自动使能六轴，重力补偿渐入 1 秒、维持 5 秒、渐卸 1 秒，原位失能并读取新反馈。全程不回零，MIT 的 Kp 和 Kd 均为 0。`--duration` 只调整维持补偿的时间。

## 更换姿态和查看汇总

在两次运行之间确认失能并重新支撑好，再把命令中的 `near_zero` 换成符合实际姿态的标签。可选标签依次为 `near_zero`（接近零位）、`middle`（中间工作位）、`reach`（前伸）、`wrist_up`（手腕上仰）、`wrist_down`（手腕下俯）。只测能够可靠支撑的姿态。重复同一标签会新增记录。若不同标签的六轴起始角度均相差不足 1°，汇总会提示核对标签。

以下命令只查看已有结果，不连接电机。

```bash
cd ~/reBotArm_control_py
.venv/bin/python tools/identification/rs_gravity_survey.py --summary
.venv/bin/python tools/identification/dm_gravity_survey.py --summary
```

原始 CSV 和 `summary.csv` 位于 `logs/gravity_survey/<rs或dm>/<分组>/<重力模型>/`。默认分组是 `default`。更换实机、模型或负载条件时，建议在采集和查看命令中指定相同的新分组，如 `--session arm02`。

- 每轮使用最长的连续稳定片段，要求六轴均有与上一指令对齐的反馈，且连续时长至少 0.5 秒。中断、失能复查未通过或稳定时间不足时，已采到的数据保存在原始 CSV 中，该轮不进入汇总。
- 每轮汇总六行，记录起始和稳定角度中位数、关节偏移、稳定角度峰峰值、力矩指令和反馈、逐样本残差中位数和标准差、滤波 Iq 和温度。末端位姿变化由两组角度中位数分别做正运动学计算。每行的 `source` 指向该轮原始记录。
- `residual_nm` 表示驱动反馈减上一条力矩指令。外部支撑会影响姿态，残差不能直接当作重力模型误差。程序不会自动修改零点、URDF 或辨识参数。

## 自动换姿态采集

`--auto` 会实际移动机械臂。启动前让空夹爪机械臂处于有固定承托的近零位，六个关节均在零位 ±5° 内。停掉其他控制程序，确保底座固定、整段去程和回程净空，线缆留有余量，现场人员远离机械臂并能随时急停。必须有不会妨碍运动的独立防坠措施，不能沿用手动模式下固定住手臂的方式。失联、过温、跟踪异常或 Ctrl+C 可能在当前位置直接失能。

先用两点路线预览。以下命令只计算模型，不连接硬件。

```bash
cd ~/reBotArm_control_py
.venv/bin/python tools/identification/rs_gravity_survey.py --auto --count 2 --dry-run
.venv/bin/python tools/identification/dm_gravity_survey.py --auto --count 2 --dry-run
```

**RS 两点实机测试**

```bash
cd ~/reBotArm_control_py
.venv/bin/python tools/identification/rs_gravity_survey.py --channel can0 --auto --count 2
```

**DM 两点实机测试**

```bash
cd ~/reBotArm_control_py
.venv/bin/python tools/identification/dm_gravity_survey.py --channel /dev/ttyACM0 --auto --count 2
```

程序先采集失能基线，以实测起点预览各测点的关节角、末端坐标和预计重力前馈。检查包含目标限位、重力力矩范围及按最大关节间隔 1° 采样的非相邻连杆自碰撞。夹爪取模型零位，未覆盖实物工具、环境和支撑架。检查通过且现场确认后，在交互终端输入 `START` 回车才会使能。不要在运动范围内手扶、推拉或换姿态。

`--count` 取 2 到 5，省略即采集全部五点。下表给出 J2、J3、J4 的目标角度。除起点外，其余测点的 J1、J5、J6 为 0°。近零位以启动时的实测位置为准，零点附近略超行程的读数会把目标裁到模型边界。

| 顺序 | 标签 | RS (°) | DM (°) |
| --- | --- | --- | --- |
| 1 | near_zero | 实测起点 | 实测起点 |
| 2 | middle | 10, 25, 0 | −10, −25, 0 |
| 3 | reach | 30, 30, 0 | −30, −30, 0 |
| 4 | wrist_up | 30, 30, 12 | −30, −30, −12 |
| 5 | wrist_down | 30, 30, −10 | −30, −30, 10 |

- 使用五次多项式插值，目标关节峰值速度不超过 8°/s。进入目标 ±1° 且最近约 0.25 秒内每轴角度峰峰值不超过 0.1° 后开始统计，每点持续稳定采集 `--duration` 秒，默认 5 秒。正常完成后经已访问的前伸位、中间位返回起点，渐卸并复查失能。
- 只有最后返回近零位超时时，程序才会比较第一测点在相同保持增益下的稳定姿态。若过去至少 0.5 秒内每轴始终距带载起点不超过 1°、距原目标不超过 1.5°，且峰峰值不超过 0.1°，程序会提示返回偏差，记录 `return_offset` 并按原目标渐卸。其余超时会报告实测误差和波动，仍按异常处理。异常退出也会尝试读取失能反馈，复查失败时请勿假设已经失能。
- 输入 `q` 回车请求提前返回，控制和反馈正常时沿已走过的路线折返。采集未能持续稳定时也会尝试返回。紧急情况下使用现场急停。软件中止不能替代现场急停。
- 自动模式采用 MIT 位置保持和重力前馈，记录目标角、Kp/Kd 和重力前馈。汇总中的角度和末端位姿变化均相对目标，`feedback_minus_ff_nm` 包含位置保持作用，不能与手动纯重力残差直接合并。初始基线、转场、未稳定和返回段不计入稳态结果。
- RS 自动运动期间，若状态反馈正常且状态角在 ±π 内，但 `mechPos` 绝对值超过 2π，整次运动最多复读一次。沿用该批次原有的 100 ms 截止时间，复读位置必须与前后两帧状态角均相差不超过 2°。成功复读时原值记在 `rejected_mech_pos_rad`。一般位置冲突、故障、超时或复读失败仍会中止，可能在工作位失能。
- 原始记录和汇总位于 `logs/gravity_survey/<rs或dm>/<分组>/<重力模型>/auto/`。中断或未完成时保留已采集的原始记录，仅整轮完成并通过失能复查才追加汇总。查看自动采集结果时保留 `--auto` 和对应的 `--session`。

```bash
cd ~/reBotArm_control_py
.venv/bin/python tools/identification/rs_gravity_survey.py --auto --summary
.venv/bin/python tools/identification/dm_gravity_survey.py --auto --summary
```

## 双向重复采集

用 `--bidirectional` 检查从两侧接近同一目标时的落点差异。沿用上面自动模式的现场准备、确认、返回及异常处理。先加 `--dry-run` 可离线预览。实机运行时确认路径净空、固定承托、独立防坠和急停就绪后，再输入 `START` 回车。运动过程中不要手扶或推拉。

**RS 实机**

```bash
cd ~/reBotArm_control_py
.venv/bin/python tools/identification/rs_gravity_survey.py --channel can0 --bidirectional --pose middle --joint 4 --repeats 3 --duration 3
```

**DM 实机**

```bash
cd ~/reBotArm_control_py
.venv/bin/python tools/identification/dm_gravity_survey.py --channel /dev/ttyACM0 --bidirectional --pose middle --joint 4 --repeats 3 --duration 3
```

- `--pose` 可选 `middle`（默认）或 `reach`。从起点到达工作位后，只改变 `--joint` 指定的关节目标，可选 2、3、4，默认 4。其余五轴保持工作位目标。
- `inc` 从目标角减 5° 的位置递增接近，`dec` 从目标角加 5° 的位置递减接近。方向按各自的关节角读数定义。先在偏置点停稳，再回到同一个目标采集。偶数轮先做 `dec`。仅目标处的稳定保持段计入结果。
- `--repeats` 为 1 至 5 轮，默认 3 轮。上面的命令共采集 6 次，每次稳定保持 3 秒。正常完成后返回起点并渐卸。输入 `q` 回车会取消余下测点，反馈正常时经工作位返回，不重复已完成的动作。
- 数据位于 `logs/gravity_survey/<rs或dm>/<分组>/<重力模型>/bidirectional/`。原始 CSV 包含转场和回程，`summary.csv` 每次记录六轴稳态结果，`pairs.csv` 按同次运行、同轮、同关节配对。中断或失能复查失败时仅保留原始记录。
- 角度误差按实测减目标计算，`diff_*` 按递增减递减计算。`gap_mm` 是两次稳态关节角经正运动学估算出的末端位置间距。对比方向间角度差和同方向重复极差，判断偏差是否随接近方向重复出现。驱动反馈含位置保持作用，不能直接用作摩擦补偿量。

离线查看各次运行的配对结果

```bash
cd ~/reBotArm_control_py
.venv/bin/python tools/identification/rs_gravity_survey.py --bidirectional --summary
.venv/bin/python tools/identification/dm_gravity_survey.py --bidirectional --summary
```

多姿态工具用于检查同一姿态的重复定位和方向差异。需要重新辨识模型时，可参考 [B601 静态参数辨识](https://github.com/hopcan/Static-Parameter-Identification) 的多姿态六轴双向采集和 [B601 动力学参数辨识](https://github.com/hopcan/Dynamic-Parameter-Identification) 的激励轨迹采集。单关节重复定位数据缺少其余轴的双向激励，不能直接替代这两套数据。两个仓库的 RS 静态参数版本有差异，做对比时应记录所用的模型和参数文件。

## RS 六轴双向采集与 Hopcan 导出

本地适配工具沿用自动采集的控制和保护流程。使用上游姿态计划，CSV 至少需有 `order` 和 `q_joint1` 至 `q_joint6`，角度单位为弧度。以下为使用本地计划的离线预览，计划文件需另行提供。

```bash
.venv/bin/python tools/identification/rs_hopcan_static.py --dry-run --orders 70 71 \
    --plan logs/gravity_survey/rs/hopcan/rs_hw_static_plan.csv
```

选择的重力模型用于预览和运动前馈。运行记录保存在 `logs/gravity_survey/rs/hopcan/<时间戳>/raw.csv`。导出的 `rs_joint_angles.csv` 使用实测位置和驱动反馈力矩，保持上游的 19 列格式。发生异常时可能仅保留原始数据和完整配对的 `rs_joint_angles_partial.csv`。采集不会覆盖正在使用的辨识参数。

### RS 折叠区专项补采

[折叠区计划](plans/rs_folded.csv) 用于排查小臂折回、夹爪略上仰时的持续上翘。10 个目标各从两个方向接近，共 20 次计划停留。本机采集时 124 号两次未连续判稳，其余 9 个完整姿态已用于可选的 `static-121` 模型。默认 112 姿态模型保持不变。下表为指令角度，J1、J5、J6 的目标均为 0°。CSV 使用弧度。

| 编号 | J2 (°) | J3 (°) | J4 (°) |
| --- | ---: | ---: | ---: |
| 120 | 14 | 21 | 8.5 |
| 121 | 13.5 | 25 | 8.5 |
| 122 | 14 | 30 | 8.5 |
| 123 | 14.5 | 34 | 8 |
| 124 | 15 | 37 | 8 |
| 125 | 15.5 | 40 | 8 |
| 126 | 16 | 43 | 8 |
| 127 | 16.5 | 46 | 4 |
| 128 | 15 | 37 | 0 |
| 129 | 14 | 30 | 0 |

对比 124 和 128、122 和 129，每对只改变 J4。J2 在 0° 时无法从下侧接近，计划为双向接近和重力下沉留出了空间。照片无法确定六轴实测角度，这组点仅覆盖相邻区域。后续评估覆盖范围时应使用停稳后的实测角度。

本地工具可离线预览整组，或将 `--folded` 换成 `--orders 124 128` 预览一对。原计划与补采计划分开选择。Hopcan 原采集脚本的 `--plan` 可直接读取这个 CSV。独立文件能避免原脚本默认均匀抽取 100 个点时漏掉新增测点。原脚本和本地工具的运动控制不同，实测落点可能有差异。

```bash
cd ~/reBotArm_control_py
.venv/bin/python tools/identification/rs_hopcan_static.py --folded --dry-run
```

**进出零位的间隙待核实。** 在 Hopcan 固定夹爪模型的离线回放中，按零穿透阈值检查时，进出零位附近的 link2 和 link5 有轻微几何重叠。仅凭模型无法判断实物是否接触。在核实间隙与异常上翘原因前，请仅做离线预览。
