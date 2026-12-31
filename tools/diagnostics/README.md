# RS 和 DM 六轴静态力矩诊断

在项目根目录运行下列命令。RS 的重力前馈和[案例 11、12](../../README_zh.md#rs-辨识模型与重力补偿)共用参数文件。本工具默认使用 112 姿态带偏置版 `rs_static_112.npz`，加 `--gravity-model static-121` 可使用案例 11、12 默认的 121 姿态带偏置版。还可选 `static-no-offset` 或 `dynamics` 对比无偏置版和原动力学模型。DM 只使用自身的 URDF。原始 CSV 的 `gravity_model`、`gravity_file` 列记录所选模型和参数文件。

一次采集失能基线与重力补偿两段数据。请先关闭其他控制程序，确认六轴失能，空夹爪，全程用可靠的机械支撑保持姿态不变。只运行对应机型的命令。测试期间不要推拉手臂。

**RS** 默认使用 `can0` 和 112 姿态静态重力模型（带偏置）。

```bash
.venv/bin/python tools/diagnostics/rs_torque_diagnostics.py --gravity
```

**DM** 默认使用 `/dev/ttyACM0` 和配置中的 DM URDF，未加载额外的辨识参数。

```bash
.venv/bin/python tools/diagnostics/dm_torque_diagnostics.py --gravity
```

- `--gravity` 先采集 2 秒失能基线，然后自动使能六轴。MIT 的 Kp 和 Kd 均为零，重力前馈在 1 秒内渐入，满额补偿 5 秒，再用 1 秒卸力并请求失能。不驱动夹爪。静态诊断不回零，过温达到回零阈值时直接请求失能。Ctrl+C 或采样异常也会请求失能，可能没有渐卸过程。
- 使能后允许姿态逐步变化。启动时检查约 0.25 秒内的位移，停稳后改用当前姿态作为固定参考，最迟在满额补偿 1 秒后固定参考。任一轴相对相应参考的位移超过 3° 仍会中止。失能基线和使能前仍检查 0.5° 的静态漂移。
- 去掉 `--gravity` 只采集失能反馈。用 `--duration` 指定满额补偿或单独失能采集秒数（1–60），`--channel` 更换接口，`--dry-run` 离线核对配置。
- 目标采样率为 50 Hz，终端显示实际周期和各轴力矩统计。每次在 `logs/` 保存一份 CSV，每批六行。按 `phase` 区分 baseline、ramp_up、settling、gravity 和 ramp_down。满额补偿期间，最近 0.25 秒内六轴各自峰峰值均不超过 0.1° 的批次标为 gravity，其余标为 settling，保留数据但不计入静态统计。等待稳定不会延长测试。时间以秒计，相对于首批采样。状态帧、RS 参数读取和指令发送分别计时，六轴依次读取。
- `feedback_nm` 是驱动器反馈，`command_nm` 是本批读取后发送的力矩。用 `residual_nm` 查看反馈减去上一条已发送指令的差值。RS 记录滤波电流 `iq_filtered_a`，DM 该列为空。日志没有 MIT 目标电流或独立的关节力矩测量，不能仅凭残差确定外力或电流环带宽。
