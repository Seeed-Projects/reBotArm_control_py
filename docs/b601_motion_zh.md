# B601 运动控制与外部辨识使用手册

适用于 B601-RS 和 B601-DM。第一步建议运行下面的内存仿真，然后阅读[离线验证记录](b601_validation_zh.md)和[模型来源](../urdf/README.md)。本次开发没有接入任何机械臂。所有运动数据均来自仿真，辨识验证还使用了 Hopcan 已存档的测量记录。

## 三个仓库如何配合

对使用者来说，只需要运行一个 Python SDK。控制输入、反馈和控制包都由 control_py 管理。另两个仓库可以分别更新、验证，运行机械臂时不必同时启动它们。

```text
用户的 Python 程序
    │  move_to_ik / move_to_pose / move_linear_pose / follow_joint_trajectory
    ▼
RebotArmEndPose
    ├─ 调用线程      IK → 路径生成 → 关节时间参数化 → 整段碰撞检查
    │                 ↑ 官方 reBot-DevArm 的几何、限位、TCP 和网格
    │  当前轨迹及下一次交接
    ▼
单个控制回调  ←  带时间信息的实际位置、速度、驱动与温度状态
    ├─ 轨迹采样、跟随节奏、到位判断、保持
    ├─ MIT        角度、角速度、Kp、Kd、力矩  ←  MotionDynamics
    │                                          ↑ 官方标称模型或用户的 Hopcan 文件
    └─ POS_VEL    角度、速度上限
    ▼
同一组驱动接口
    ├─ RebotArm      → MotorBridge → RS 或 DM           本次未连接
    └─ SimulatedArm  → 内存驱动    → MuJoCo → 反馈      本次实际验证
```

| 项目 | 在本次集成中承担的工作 | 运行 SDK 时是否需要源码 |
| --- | --- | --- |
| [control_py](../reBotArm_control_py) | 对外 API、运动学、轨迹、动力学、控制回调、驱动和仿真 | 使用源码或已安装的 wheel |
| [Hopcan](https://github.com/hopcan/Parameter-Identification/pull/1) | 外部拟合、导出和模型验证，结果通过文件传入 | 否。没有自己的文件就用标称模型 |
| [PolicyIK](https://github.com/LAN-GER/Rebot-PolicyIK/pull/1) | 参考接管、连续解、路径检查、跟随与保持方法，在独立环境比较策略效果 | 否。SDK 采用数值 IK，不加载 PPO 模型 |

集成时主要核对四件事。几何坐标要一致，工具质量只计一次，重力与独立偏置不能重复叠加，报文要能表达选定的补偿。仿真共用控制器，驱动器内部响应、总线负载和实机机械特性仍要另测。

要复现 PolicyIK 的正面画圆、定尖绕点、水平与竖直矩形，请先读[案例 14、15 试机步骤](b601_shapes_zh.md)。默认只离线检查，`--sim` 可带反馈运行，`--real` 会接管并自动运动。

## 1. 从源码运行

在仓库根目录用 Bash 执行。SDK 需要 Python 3.10 或 3.11。使用独立目录可保留已有的 `.venv`。下面各节的 `$PY` 是这个环境的解释器。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-b601"
uv sync --frozen --python 3.11 --extra simulation --extra identification --extra test
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
"$PY" -m example.sim.b601_motion --arm rs
"$PY" -m example.sim.b601_motion --arm dm
"$PY" -m example.sim.b601_motion --arm dm --mode mit
```

[这个示例](../example/sim/b601_motion.py)包含原有的 IK、原位姿轨迹、新增的点到点、姿态变化直线、固定姿态直线、运动中换目标和连续关节路点。它以 `SimulatedArm` 代替物理接口。每次 `sim.step()` 调用一次真实 SDK 控制回调，再积分 MuJoCo。没有后台时钟，必须主动推进才能到位。示例会校验完成状态，失败会抛出异常。

- 运行 SDK 本身无需安装 Hopcan、PolicyIK、PyTorch 或 OMPL。`simulation` 提供 MuJoCo 和 Pillow，`identification` 提供复算历史记录所需的 SciPy，`test` 提供 pytest。
- 也可在独立环境执行 `python -m pip install ".[simulation,identification,test]"`。wheel 自带硬件 YAML、官方 URDF、网格和旧版随包标定文件。`example`、`tools` 及本文档请从源码目录运行。SDK 使用的 Pinocchio 对应 PyPI 的 `pin` 包。Linux 上请保持锁文件中的 Pinocchio 和 TinyXML2 组合。
- 数值仿真与预检不需要图形桌面。静态曲线可用 `MPLBACKEND=Agg`。MP4 需要 ffmpeg、H.264 编码器及可用的 OpenGL 后端。Linux 无显示器可使用 Mesa EGL。装有 Noto Sans CJK 时视频使用中文标签。
- 既有 `example/` 中包含会接线、使能、回零的硬件程序。本文的 `simulation.preflight` 完全离线。原案例 11、12 的 `--preflight` 涉及设备访问，请勿混用。

## 2. 机型、单位与控制模式

| 机型 | 配置文件 | 官方 TCP | J2、J3 行程 rad | 默认模式 | 外部力矩 |
| --- | --- | --- | --- | --- | --- |
| B601-RS | `rebotarm_rs.yaml` | `gripper_end` | [0, 3.14] | MIT | 支持 |
| B601-DM | `rebotarm_dm.yaml` | `end_link` | [−3.14, 0] | POS_VEL | 仅显式选 MIT 时支持 |

六轴依次为 `joint1` 到 `joint6`。关节角和 RPY 用 rad，基座坐标系位置用 m，时间用 s。RPY 依 roll、pitch、yaw 输入，旋转矩阵为 Rz(yaw) Ry(pitch) Rx(roll)。姿态路径使用 SO(3) 或 SE(3) 插值。命令行的 `--start-deg`、`--delta-mm` 等带单位的参数另有标注。夹爪电机角与指尖平动距离不可互换。

- MIT 下发参考角、参考角速度、Kp、Kd 和限幅前馈力矩。默认增益来自相应 YAML，控制器不自行提高增益。前馈限幅约束传出的力矩字段。电机内部还会叠加位置与速度反馈，单靠软件前馈限幅无法保证物理总力矩。
- POS_VEL 发送角度与正的速度上限，保持原位置速度控制方式。平滑规划、轨迹衔接、限位、碰撞检查和到位等待均有效。此包没有力矩通道。传入辨识文件、`Compensation` 或非零笛卡尔力矩阻尼会报错。需要前馈时必须明确指定 `arm_control_mode="mit"`，离线命令用 `--mode mit`。
- `RebotArm` 是实际设备接口。构造时通过 YAML 选择机型。将它传给运动控制器后，`start()` 会连接并使能设备。本文所有可执行运动示例都使用模拟接口。

## 3. 普通运动与连续目标

最短的离线固定姿态平移示例在基座 X 方向移动 5 mm，目标由当前反馈计算。

```python
import numpy as np
import pinocchio as pin

from reBotArm_control_py.controllers import RebotArmEndPose
from reBotArm_control_py.kinematics import pad_q_for_model
from reBotArm_control_py.simulation.plant import SimulatedArm

sim = SimulatedArm("rs", np.deg2rad([8, 44, 71, -14, 14, -12]))
ctrl = RebotArmEndPose(sim)
ctrl.start()
try:
    data = sim.model.createData()
    pin.framesForwardKinematics(sim.model, data, pad_q_for_model(sim.model, sim.feedback[0], 6))
    tcp = data.oMf[sim.model.getFrameId(sim.end_effector_frame)]
    target = tcp.translation + np.array([0.005, 0., 0.])
    if not ctrl.move_linear_pose(*target, duration=1.):
        raise RuntimeError(ctrl.last_error)
    for _ in range(int(10 * sim.rate)):
        sim.step()
        if not ctrl.is_moving():
            break
    if not ctrl.wait_until_idle(0):
        raise RuntimeError(ctrl.last_error or "等待到位超时")
finally:
    ctrl.end(home=False)
```

| 调用 | 意义 |
| --- | --- |
| `start()` | 准备模型和碰撞几何，读取使能前后姿态。首包从实测位置接管。 |
| `move_to_ik(x,y,z,roll=0,pitch=0,yaw=0)` | 旧六维 IK 接口。省略欧拉角表示目标姿态为三个零角。规划同步关节路径。 |
| `move_to_traj(x,y,z,roll=0,pitch=0,yaw=0,duration=2.)` | 原 SE(3) 测地线。含转动时，位置可以走弧线。旧接口传入非正时长时依距离选时。 |
| `move_to_pose(x,y,z,roll=None,pitch=None,yaw=None,*,duration=None,position_only=False)` | 点到点。省略 RPY 保持交接点姿态。`position_only=True` 放开姿态约束，此时不要传 RPY。 |
| `move_linear_pose(x,y,z,roll=None,pitch=None,yaw=None,*,duration=None)` | 基座下 XYZ 直线。省略 RPY 保持姿态，指定全部三个角时同时旋转。直线不可行会拒绝。 |
| `follow_joint_trajectory(waypoints,*,duration=None)` | 按序通过给定的六轴绝对角路点。要求每点到位停稳时可分次提交并等待。 |
| `is_moving()` | 有在执行或等待稳定的轨迹时返回 True。故障也会结束运动，须结合到位结果判断。 |
| `wait_until_idle(timeout=None)` | 等待反馈稳定。`timeout=0` 只查询。调用方等待到期返回 False，尚在执行的安全轨迹仍可继续。 |
| `end()` | 正常结束沿检查过的轨迹停车，随后断开。发生拒绝、控制异常或上下文异常时跳过自动回零。`end(home=False)` 显式跳过回零。 |

夹爪保持原接口。`set_gripper_target(pos)` 使用电机角度，单位 rad，未预设目标时从当前反馈接管。旧版的 `open_gripper()` 会清零夹爪 MIT 增益，`close_gripper()` 只把目标置零，未恢复增益。这两个便捷方法的原有行为保留，不能据此推断实际开度或夹持力。本次测了反馈和发包，未验证夹爪接触和抓取。

运动请求返回 True 表示已接受，False 时读取 `last_error`。失败的请求不会替换在途安全轨迹。**规划拒绝不会自动停止上一条运动。** 先检查接受结果，再检查完成结果。`wait_until_idle` 的返回值只表示会话是否空闲且未故障，不能单独证明某条目标被接受。

连续点到点命令从当前轨迹的未来状态开始，继承位置、速度、加速度。保留一条当前轨迹和一个可被更新的下一目标。优先选择当前轨迹前方 120 ms 的交接点，离终点更近时用终点。若规划错过交接点，会尝试前方 250 ms 的状态，必要时在前段终点静止衔接。接续仍检查整段路径。需要经过全部路点请使用 `follow_joint_trajectory`。直线和原 SE(3) 路径从静止交接点开始，以免改变几何约束。

## 4. 使用自己的辨识文件

控制器按调用方明确指定的路径加载文件，不在当前目录、标定目录或其他仓库中搜索。可以把每台机器的文件放在自己管理的 `calibration/rs/`、`calibration/dm/` 下，也可以使用绝对路径。`calibration/` 默认不进 Git。不要把不同机械臂、夹爪、载荷和零位标定混放。

### 在 Hopcan 完成辨识

[Hopcan PR #1](https://github.com/hopcan/Parameter-Identification/pull/1) 提供两种机型与本版几何配套的固定夹爪模型、记录和导出脚本。下列命令在**新目录**准备与案例 13 相同的版本。历史评测使用的提交见[验证记录](b601_validation_zh.md)。已有对应工作树可直接设置 `HOPCAN`，不必再下载。

```bash
git clone https://github.com/hopcan/Parameter-Identification.git ../hopcan-b601
git -C ../hopcan-b601 fetch origin refs/pull/1/head
git -C ../hopcan-b601 switch --detach ba86a38c1104d2e802e134abe576d7b15b747abb
HOPCAN="$(cd ../hopcan-b601 && pwd)"
```

如果指定的工作树已有对应样本文件，可跳过拟合和导出直接做离线对比。辨识使用独立的环境。以下是本次 Linux 复算所用的主要依赖。

```bash
uv venv --python 3.11 "$HOPCAN/.venv-fit"
FIT="$HOPCAN/.venv-fit/bin/python"
uv pip install --python "$FIT" pin==3.9.0 cmeel-tinyxml2==11.0.0 numpy==2.3.5 \
  scipy==1.17.1 cvxpy==1.10.0 matplotlib==3.11.2 mujoco==3.8.1 pyyaml
```

使用自己的数据时，先在 Hopcan 项目中按相应机型准备静态姿态记录、动态训练和独立验证记录。运动采集、激励设计与设备操作由该项目负责。本次只读取存档。下面的 `--mode real` 选择实测记录文件，**不会采集**。脚本会更新 Hopcan 结果目录，为保留旧结果，建议在副本上执行。两阶段流程先拟合静态重力和偏置，再拟合动态惯性与摩擦，最后导出物理惯量。

```bash
(
  cd "$HOPCAN"
  export MPLBACKEND=Agg
  for arm in rs dm
  do
    "$FIT" Static-Parameter-Identification/src/identify_static.py --model "$arm"
    "$FIT" Dynamic-Parameter-Identification/src/identify_dynamics.py \
      --model "$arm" --mode real --vel-mode diff --trim-edges 15 --filter-cutoff 5 --no-plot
    "$FIT" Dynamic-Parameter-Identification/src/export_identified_urdf.py --model "$arm"
  done
)
```

5 Hz 低通、差分速度和两端各裁 15 帧用来复现该 PR 的记录处理。自己的采样频率和激励频带改变时，应在 Hopcan 评估滤波、激励质量、验证误差和物理一致性。保留一套配对文件与原始报告，避免只看训练误差。

### 把结果交给 SDK

案例 13 生成的 RS 扩展 URDF 请单独传给 `identified_urdf`。它会复用原加载器的标定坐标转换、独立重力基参数和偏置。完整采集及在 14、15 中使用的方法见 [RS 从头采集和试机](b601_shapes_zh.md#rs-从头采集和试机)。以下示范另一个来源的普通 Hopcan 文件。

```bash
DYN="$HOPCAN/Dynamic-Parameter-Identification"
STA="$HOPCAN/Static-Parameter-Identification/results"
RS_U="$DYN/reBot-B601-RS_fixend/urdf/ReBot_Arm_RS_identified.urdf"
DM_U="$DYN/reBot-B601_DM_fixend/urdf/reBot-DevArm_identified.urdf"
RS_N="$DYN/result/ident_rs_real/rs_real_identified_params.npz"
DM_N="$DYN/result/ident_dm_real/dm_real_identified_params.npz"

# 仅使用物理 URDF
"$PY" -m example.sim.b601_motion --arm rs --identified-urdf "$RS_U"
"$PY" -m example.sim.b601_motion --arm dm --mode mit --identified-urdf "$DM_U"

# 使用配套的两阶段参数
"$PY" -m example.sim.b601_motion --arm rs --identified-urdf "$RS_U" --identified-npz "$RS_N"
"$PY" -m example.sim.b601_motion --arm dm --mode mit --identified-urdf "$DM_U" --identified-npz "$DM_N"

# 只有静态文件时
"$PY" -m example.sim.b601_motion --arm rs --identified-npz "$STA/id_rs/real/rs_static_robust_wls.npz"
"$PY" -m example.sim.b601_motion --arm dm --mode mit --identified-npz "$STA/id_dm/real/dm_static_robust_wls.npz"
```

Python 里只需把路径传给 `RebotArmEndPose(sim, identified_urdf=path)` 或 `RebotArmEndPose(sim, arm_control_mode="mit", identified_urdf=path, identified_npz=archive)`。机型、文件拓扑等在连接之前核验。要单独验证文件、计算某一姿态的力矩，可使用 `MotionDynamics(sim.model, path, archive)`，其 `gravity(q)`、`friction(dq)`、`torque(measured, q, dq, ddq)` 均接受六轴数组，输出 N·m。用 `urdf_sha256` 和 `npz_sha256` 核对实际文件。

| 提供的文件 | 重力、偏置 | 惯性、科氏力和离心力 | 摩擦 |
| --- | --- | --- | --- |
| 均省略 | 官方闭合夹爪重力 | 官方惯量 | 无外部摩擦项 |
| 案例 13 的扩展 URDF | 内嵌静态拟合及偏置 | 静态版用所附惯量和转子项，融合版用 `pi_phys` | 融合版用内嵌 `fv`、`fc`，默认过渡速度 0.05 rad/s |
| 普通 Hopcan `identified_urdf` | 物理惯量计算的重力，无独立静态偏置 | 物理投影后的质量、质心、惯量 | `dynamics` 中的 damping、friction |
| 仅静态 `identified_npz` | `idx_g`、`pi_hat`、`offset` | 官方惯量 | 无外部摩擦项 |
| URDF 和静态 NPZ | 同上 | URDF 物理惯量 | URDF 摩擦 |
| URDF 和两阶段 NPZ | `static_idx_g`、`static_pi_g`、`static_offset`，另按标志处理动态 `bias` | `pi_phys` 的完整精度，校验降维回归系数 | `fv`、`fc`、`coulomb_v0` |

- 动态 NPZ 配套使用导出 URDF，以检验机型和坐标。纯静态文件没有可靠机型标签，SDK 会把未拟合的重力列与当前 CAD 参数交叉验证。`f_c_static` 是配对静态保持的诊断值，不直接充当滑动库仑摩擦。
- 运动学、限位、碰撞几何全部使用官方模型。只读取外部六轴动力学和固定末端。检查关节名称、顺序、轴向、安装变换、固定 TCP、质量、质心、主惯量及三角不等式、有限数值、回归列与物理惯量。固定夹爪已并入 link6，不能再给末端重复添加相同质量。
- 传入辨识文件或额外载荷时，用含零位在内的 33 个姿态检查正定质量矩阵、重力有限性与官方力矩范围。两阶段文件还核对 URDF 和 NPZ 的重力模型及摩擦系数。文件不匹配会在构造控制器时明确报错，不会自动改用其他机型或悄悄切换驱动模式。
- 旧案例 11–13 及随包 112/121 姿态标定继续使用其原有选择规则。历史 RS 回归按原标定坐标重建，当前官方几何用于 FK 与碰撞。旧文件格式和新版 Hopcan 两阶段文件请按各自入口加载。详见[模型说明](../urdf/README.md)。
- 物理和格式校验无法证明该文件属于眼前这台机械臂。先查序列号、工具、零位、采集日期和独立验证结果。此次复算的 RS 示例在保留记录上未优于标称模型，DM 示例也有激励质量问题，均未设为默认。

## 5. 调节速度和补偿

普通用户可直接使用默认值。要调试时，先固定一条可重复的轨迹，每次只改一组变量。下面是较慢的离线配置，`sim` 用第 3 节的方式创建。

```python
from reBotArm_control_py.trajectory import MotionLimits
from reBotArm_control_py.dynamics import Compensation

limits = MotionLimits(velocity=.25, acceleration=.8, jerk=5.)
tuning = Compensation(payload_kg=0., friction_scale=.5)
ctrl = RebotArmEndPose(sim, arm_control_mode="mit", limits=limits, compensation=tuning)
```

| 参数 | 默认值与单位 | 实际效果 |
| --- | --- | --- |
| `limits.velocity` | 1 rad/s | 六轴同步时间规划，同时服从 URDF 和 POS_VEL 配置的速度上限。 |
| `limits.acceleration` | 2.5 rad/s² | 参考加速度上限。 |
| `limits.jerk` | 20 rad/s³ | 参考加速度变化率上限。以上三项均支持正标量或六轴数组。 |
| `duration` | 新接口自动选时，旧 `move_to_traj` 默认 2 s | 希望的最短时长。给定时间过短时自动延长。关节路点数及运动总时长没有人为上限。 |
| `dt`、`profile` | 0.01 s，`TrajProfile.MIN_JERK` | 规划采样与时间律。旧轨迹另支持 `LINEAR`、`TRAPEZOID`，首尾平滑过渡。控制回调频率取两机型配置的 `rate`，默认 500 Hz。 |
| `arm_control_mode` | `None` | 使用机型配置。支持 `"mit"` 或 `"posvel"`。 |
| `posvel_lead_s` | 0 s | 可选的 POS_VEL 中段提前。用于 `move_to_traj` 和 `move_linear_pose`。起止平滑归零，保证相位单调，实际提前量不超过计划时间的 1.4%。只有测得稳定的驱动滞后才有调整依据。 |
| `use_gravity_ff` | True | MIT 实测重力、随重力拟合的偏置和保持修正。关闭重力不会关闭单独配置的其他前馈。 |
| `cartesian_damping` | `None` | 基座系三轴平移阻尼 N·s/m 和三轴旋转阻尼 N·m·s/rad。非零时须给 `cartesian_damping_torque_limit`，单位 N·m。基于滤波后的实测关节速度。 |
| `identified_urdf`、`identified_npz` | 均为 `None` | 选择上一节所述的外部文件。 |

下表均为 `Compensation(...)` 的参数，只在 MIT 模式使用。

| 参数 | 默认值与单位 | 实际效果 |
| --- | --- | --- |
| `inverse_dynamics` | True | RNEA 使用同一时刻的参考位置、速度和加速度，在去重力模型上计算惯性、科氏力与离心力。 |
| `friction_scale` | 1 | 阻尼和库仑摩擦的非负倍率，零关闭。未提供摩擦数据则该项为零。 |
| `friction_speed` | `None` | 正的过零平滑速度，单位 rad/s。优先取 NPZ 的 `coulomb_v0`，否则 0.05。越大越平缓。 |
| `ripple_scale` | 0 | 可选齿槽力矩倍率。需提供对应设备的扩展数据。 |
| `torque_limit` | `None` | 默认取官方六轴 effort，单位 N·m。可进一步降低。与 `friction_scale`、`friction_speed` 一样支持标量或六个值。 |
| `payload_kg` | 0 kg | 在官方 TCP 附加已知点质量，参与重力和逆动力学。不模拟偏心工具的完整惯量。已包含在拟合中的载荷不能重复添加。 |
| `tracking_integral_rate` | 1/s | 运动中对持续误差做有限的泄漏积分，有死区和抗饱和。 |
| `hold_integral_rate` | 3/s | 停稳时修正重力或负载残差。两项积分可分别置零关闭。 |
| `hold_velocity_lead_s` | `None` | 在保持和微动时，按反馈与参考的相对速度估计尚在收敛的误差。默认 RS 为 0，DM 为 0.15 s，可置零。与 POS_VEL 的相位提前互相独立。 |

如果整段规划的关节峰值速度都在到位速度 0.025 rad/s 以内，运动中会根据该段峰速平滑调整积分倍率、泄漏和死区，让慢速微动保留已有的负载修正。普通动作在启停、换向瞬间速度虽低，仍按整段峰速使用常规跟踪参数。关闭任一积分后不启用这种混合。没有添加等待或拒绝条件。

摩擦项为 `scale × (fv × dq + fc × tanh(dq / v0))`。只有速度参考参与滑动摩擦，过零时连续。附加的齿槽力矩使用每个关节的实测角度，按 `offset_nm + Σ(cos_nm × cos(order × q) + sin_nm × sin(order × q))` 计算。下例描述自定义扩展格式，放在辨识 URDF 对应的旋转关节内。全零占位不会增加力矩。Hopcan 的标准导出无需此标签。

```xml
<torque_ripple offset_nm="0">
  <harmonic order="12" cos_nm="0" sin_nm="0"/>
</torque_ripple>
```

原 `GravityCompensation` 仍用于 MIT 拖动和重力保持，可传入相同的辨识文件、`payload_kg` 与 `arm_control_mode`。在 DM 默认配置上使用新的外部前馈时明确选择 MIT。拖动时只计算重力与对应偏置，不给手动运动添加轨迹惯量和滑动摩擦前馈。该旧类的 `end()` 会转到当前位置保持，仍有使能，不等同于 `RebotArmEndPose.end()` 的断开语义。

## 6. 接管、保护与完成状态

- **接管**。使能前后读取新鲜的关节反馈并核对驱动状态，沿用实际姿态。指令遵守官方行程。若读数在允许的零位偏差内、而指令已经落在边界，仅对该轴渐进接入 MIT 位置增益或 POS_VEL 速度上限。没有“偏差超过 0.001 rad 一律拒绝启动”的检查。重力和阻尼仍工作。自动接管不会校准编码器。
- **反馈和指令分开处理**。读数参考已有手动拖动的 0.2° 容差。折叠端按机型处理，RS 的 J2、J3 在下端允许 0.2°、2°，DM 在上端允许 2°、3°。这些只用于判断实测数据。若实测姿态本身已经碰撞，仍会拒绝。各轴指令不随容差扩展。
- **路径**。五次分段轨迹保证位置、速度和加速度连续。使用控制多边形约束整个区间。默认按关节空间弧长不大于 0.5° 的步距做离散碰撞检查，夹指使用全行程包络。点到点和回零可以尝试双向 RRT-Connect 绕行。明确给出的关节路点、直线和 SE(3) 路径不擅自绕行。当前只建模机械臂及基座 z=0 的地面，未包含实际台面边缘、工装、线缆、抓取物和人员。
- **控制周期**。IK、路径搜索、文件和模型加载不在控制回调中执行。回调按单调时钟推进，错过的周期跳过，根据最落后关节的指令与实测角度差调节节奏。差值在 0.03 到 0.065 rad 之间时，期望推进倍率从 1 连续降到 0，实际倍率平滑跟随。反馈追上后自动恢复。不按固定的 0.075 rad 跟随差停机，也不按轨迹时长倍数自动终止。若机械臂长期没有跟上，请检查外部阻挡、驱动模式、载荷和反馈。
- **到位**。参考终点固定，反馈位置、姿态、关节误差与滤波速度进入 2 mm、0.8°、0.0015 rad 和 0.025 rad/s 的窗口后，需要持续 0.16 s，已有稳定样本时采用 1.2 倍滞回。常规控制器的保持积分在误差和速度持续足够小时冻结，最长修正 2.2 s。冻结本身不会宣告成功。[RS 图形案例 14、15](b601_shapes_zh.md#rs-转场与停角)在 MIT 下按实测到位窗口固定积分。到位后没有反复 IK 微调。使用 `wait_until_idle(timeout)` 可限制调用者自己的等待时间。
- **故障**。沿用 100 ms 通信期限。控制周期超时、反馈丢失或过期、驱动故障、ID 不匹配、非有限数、按实际采样间隔与关节物理速度无法解释的位置突变、测得碰撞或发送失败会中止控制并请求失能。平滑调速后若参考速度、加速度或 jerk 超出给定的 `MotionLimits`，同样按故障处理。温度保护由原 SDK 独立处理。`estop()` 会停止写入并请求失能，不额外要求重连。软件请求不能保证设备已收到，失能后也不能依赖电机承重。
- **退出**。正常 `safe_home()` 仍使用调用者给定的速度、回零容差和等待超时。默认回零容差 0.01 rad，J2、J3 在机械行程内侧保留 0.005 rad，其他轴目标为零。`end(home=False)` 可跳过回零。连接真实设备前要为回零、温度保护和失能后的承重做好准备。

## 7. 重现离线比较

以下命令只读取本地文件。用第 1 节的 `PY` 和第 4 节的 `HOPCAN`。每次运行使用独立的输出路径，以免与不同版本的曲线和视频混用。`$OUT/index.html` 可以直接在本地浏览器打开。

### 先看标称模型

```bash
OUT=artifacts/b601/quick
"$PY" -m reBotArm_control_py.simulation.benchmark --out "$OUT" \
  --cases timed large line pose_line retarget
MPLBACKEND=Agg "$PY" -m reBotArm_control_py.simulation.report --out "$OUT"
```

### 完整对照、曲线与录像

```bash
OUT=artifacts/b601/repro
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
"$PY" -m reBotArm_control_py.simulation.benchmark --out "$OUT" \
  --hopcan-dir "$HOPCAN" --posvel-lead-ms 15
"$PY" -m tools.verify_hopcan --hopcan-dir "$HOPCAN" --out "$OUT/validation.json"
"$PY" -m reBotArm_control_py.simulation.workspace --count 480 --seed 7549 --out "$OUT/stress.json"
"$PY" -m reBotArm_control_py.simulation.takeover --out "$OUT/takeover.csv"
"$PY" -m reBotArm_control_py.simulation.tuning --hopcan-dir "$HOPCAN" --jobs 4 --out "$OUT/tuning.json"
"$PY" -m reBotArm_control_py.simulation.timing --out "$OUT" --rate 500
"$PY" -m reBotArm_control_py.simulation.report --out "$OUT"

# 选做。Linux 无屏幕渲染，需 EGL、ffmpeg 和 libx264
MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
  "$PY" -m reBotArm_control_py.simulation.replay --out "$OUT"
"$PY" -m reBotArm_control_py.simulation.report --out "$OUT" --index-only
```

- 默认包含 `rs-mit`、`dm-mit`、`dm-posvel`。`--profiles rs-mit` 可只跑一组。结果保存在 `results.json` 和 `metrics.csv`，每个运动有一份 `.csv.gz` 逐帧记录。`timing.json` 是单独的线程调度结果。调度测试宜单独运行，避免其他任务争抢 CPU。
- 只用自己的文件时，把 `--hopcan-dir "$HOPCAN"` 替换为 `--rs-urdf "$RS_U" --rs-npz "$RS_N" --dm-urdf "$DM_U" --dm-npz "$DM_N"`，NPZ 可省略。`simulation.tuning` 用 Hopcan 的示例拟合做八组配对扰动测试，可以单独跳过。`tools.verify_hopcan` 另外需要相配套的 Hopcan 代码和留出记录。
- A 重放旧 SDK 的参考和控制包，B 为新版默认，C 为新版加外部物理 URDF，C2 同时加载两阶段 NPZ。B+ 和 C+ 告知控制器实际的 150 g 点载荷。Bv 为 POS_VEL 显式假设 15 ms 驱动滞后的对照。**15 ms 是实验输入，默认仍为 0。** 详见[实验记录](b601_validation_zh.md)。
- `timed` 逐帧对比使用相同的两秒目标。`large` 的旧 IK 直接阶跃，适合观察冲击，不能据此认定新版更快。其他新接口没有对应的旧命令时，报告不构造虚假的旧数据。

### 交叉验证和自动化测试

```bash
"$PY" -m reBotArm_control_py.simulation.benchmark --out "$OUT/nominal" \
  --profiles rs-mit dm-mit --cases line timed payload delay \
  --hopcan-dir "$HOPCAN" --nominal-plant
for rate in 250 500
do
  "$PY" -m reBotArm_control_py.simulation.benchmark --out "$OUT/quant$rate" \
    --hopcan-dir "$HOPCAN" --posvel-lead-ms 15 --rate "$rate" --quantized --no-traces
  "$PY" -m reBotArm_control_py.simulation.report --out "$OUT/quant$rate" --index-only
done
"$PY" -m pytest -q tests/test_b601*.py tests/test_motion*.py
# 完整旧测试还会启动本机可视化服务。无桌面的 Linux 可使用 xvfb-run
xvfb-run -a "$PY" -m pytest -q tests
```

`--nominal-plant` 将被控对象换成官方标称惯量和独立合成摩擦，检查辨识文件与实物不一致时的表现。`--quantized` 模拟较粗的反馈和 MIT 角度量化，不代表某个固件的实际编码。`--no-traces` 只写指标。历史测试需要的可选标定仓库缺失时会跳过相应项目，使用 `-rs` 可查看原因。

## 8. 试机前后如何对照

### 用给定姿态做离线预演

本节仍然不连接设备。下面是两种机型各自的示例，先模拟保持，再做基座 X 方向 5 mm 平移。输入的六个角是**假设的物理姿态**，不要将演示角度作为实机上电指令。`--start-deg` 要在物理行程内。若研究编码器零位误差，请运行上一节的 `simulation.takeover`，它把物理角和传感器偏差分开。

```bash
"$PY" -m reBotArm_control_py.simulation.preflight --arm rs \
  --start-deg 8 44 71 -14 14 -12 --delta-mm 5 0 0
"$PY" -m reBotArm_control_py.simulation.preflight --arm dm \
  --start-deg -8 -44 -71 14 -14 12 --delta-mm 5 0 0
"$PY" -m reBotArm_control_py.simulation.preflight --arm dm --mode mit \
  --start-deg -8 -44 -71 14 -14 12 --delta-mm 5 0 0
```

省略位移只检查保持。`--target-deg` 可改用六个绝对关节角，`--payload-kg` 指定 TCP 点质量，`--speed` 默认 0.25 rad/s。加速度、jerk 为 0.8 rad/s²、5 rad/s³。`--out 文件.json` 保留模型哈希、峰值力矩、速度与误差。预演会检查 30 秒模拟窗口内是否稳定满一秒、是否出现碰撞、目标越界、实位超出反馈范围或驱动饱和。这个窗口只用于离线报告，未加入 SDK 启动或运行条件。

MuJoCo 在关节限位处允许微小的弹性偏移。`mechanical_limit_ticks` 记录任一轴的模拟实位越过机械边界的采样数，`peak_mechanical_excess_rad` 记录六个轴各自的最大偏移，单位 rad。全零折叠时可能有非零读数。初始物理角、请求和逐帧参考仍按官方行程检查。真实设备的编码器零点与仿真偏移是两件事。

### 现场记录顺序

1. 确认机型、固件、驱动模式、轴向和限位、基座固定方式、夹爪与载荷、零位、台面和回零路径，准备独立急停和机械支撑。`config/rebotarm.yaml` 当前指向 RS。DM 需要选自己的配置。可显式传入 `RebotArm("rebotarm_dm.yaml")` 或配置的绝对路径，避免改动安装目录。不要在同一段测试中切换多项设置。
2. 先看原位接管。记下使能前后的角度、首包参考、抓手状态、反馈间隔、驱动温度与异常。出现意外运动、持续振荡、异响、升温或丢帧时终止试验，按设备停机流程处理。确认正常后再从小范围空载、单次到位、直线、换向逐步扩展。正常 `end()` 可能回零，`end(home=False)` 断开后不能靠电机承重。
3. 首轮用标称模型留一组基线，再用本机配套文件复测。同一姿态、时长、负载、增益、控制频率各测多次，保存原始数据及异常轮次。请勿在真机重放仿真的旧阶跃、碰撞、越限或故障注入场景。POS_VEL 与 MIT 分开统计。
4. 若有外部测量设备，先标定基座与 TCP，统一采样时钟，记录实测位姿和理想时变目标。编码器 FK 可用于检查跟随，无法单独验证外部定位精度、齿隙和挠曲。另看反馈间隔尾部、力矩峰值、温升、超调、稳态漂移与是否有持续摆动。

### 统一评分

`tools/assess_b601_motion.py` 只读取 CSV 或 CSV.gz。以下是可以直接复算的仿真样本。

```bash
"$PY" -m tools.assess_b601_motion "$OUT/rs-mit_timed_B.csv.gz" \
  --baseline "$OUT/rs-mit_timed_A.csv.gz" --duration 2 --out "$OUT/score.json"
```

外部记录使用以下表头，单位分别是秒、毫米和 xyzw 顺序的单位四元数。`ref_` 表示与实际测量同时刻的目标。`--baseline` 可省略，`--duration` 是运动段时长，单位秒。

```csv
time_s,x_mm,y_mm,z_mm,qx,qy,qz,qw,ref_x_mm,ref_y_mm,ref_z_mm,ref_qx,ref_qy,ref_qz,ref_qw
```

时间从运动开始计算、严格递增，第一帧和相邻间隔均不超过 50 ms。参考结束后保持不动并记录至少 1.16 s。工具直接使用原时标，不用对齐延迟的方法消掉跟随误差。目标相差超过 0.05 mm 或 0.05° 时不会计算相对提升。

建议评估最后一秒的**最坏**位置和姿态误差，先看能否一直在 2 mm、0.8° 内，再争取 1 mm、0.5°。抖动峰峰值参考 0.3 mm，对相同的两秒目标可争取跟踪 RMS 下降 30%。这些是试机观察目标，不会限制 SDK。实测误差小于测量设备分辨率时，应报告仪器分辨率与重复性，避免用仿真小数位表示实机精度。
