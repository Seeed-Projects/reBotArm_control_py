import argparse
import csv
from pathlib import Path
import time

import numpy as np
from motorbridge import Controller
from rebotArm_handle import reBotArm_handle

ROOT = Path(__file__).resolve().parent.parent

MODELS = {
    "dm": {
        "arm_version": "rebotDM",
        "plan": ROOT / "results" / "hardware_dm" / "dm_hw_static_plan.csv",
        "out": ROOT / "results" / "hardware_dm" / "dm_joint_angles.csv",
        "transports": ("serial", "pcan"),
        "default_transport": "serial",
        "interpolate": False,
    },
    "rs": {
        "arm_version": "rebotRS",
        "plan": ROOT / "results" / "hardware_rs" / "rs_hw_static_plan.csv",
        "out": ROOT / "results" / "hardware_rs" / "rs_joint_angles.csv",
        "transports": ("pcan",),
        "default_transport": "pcan",
        "interpolate": True,
    },
}

DEFAULT_CHANNELS = {
    "serial": "COM16",
    "pcan": "can0",
}
DEFAULT_BAUDRATE = 921600

NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
TAU_NAMES = ["t_joint1", "t_joint2", "t_joint3", "t_joint4", "t_joint5", "t_joint6"]
DIR_NAMES = [f"dir_{n}" for n in NAMES]

DELTA = 0.10        # 双向采集的预偏移量 (rad)
MARGIN = 0.06       # 预偏移位形距实机限位的余量 (rad)
MIN_OFF = 0.03      # 预偏移有效下限 (rad)，低于此该侧形不成足够位移
MAX_POSES = 100     # 均匀抽样上限（0 表示跑完整个计划文件）
N_FRAMES = 50       # 稳定后采样帧数（50 * 0.02s = 1.0s）
V_TOL = 0.02        # DM 目标点判稳速度阈值 (rad/s，适配 4310 真实速度量程)
POS_TOL = 0.02      # DM POS_VEL 模式目标点判稳位置误差阈值 (rad)
MIT_POS_TOL = 0.35  # RS MIT 模式允许重力下垂的防卡死位置容差 (rad)
RS_V_TOL = 0.08     # RS 目标点判稳速度阈值 (rad/s，容忍灵足速度反馈底噪)
RS_PRE_V_TOL = 0.15 # RS 预偏移点粗判稳速度阈值 (rad/s)
RS_STEP_TOL = 0.003 # RS 相邻轮询位置变化阈值 (rad / 0.05s)，确认真正静止
N_STILL = 4         # 目标点连续静止次数（4 * 0.05s = 0.2s）
PRE_V_TOL = 0.10    # DM 预偏移点粗判稳速度阈值 (rad/s)
PRE_POS_TOL = 0.05  # DM 预偏移点粗判稳位置误差阈值 (rad)
PRE_N_STILL = 2     # 预偏移点连续满足次数（仅用于定靠近方向）
POLL_DT = 0.05      # 判稳轮询间隔 (s)

# RS MIT 模式中间插值参数（缓起缓停，避免阶跃过快和动静大）
INTERP_DT = 0.02    # 插值下发周期 (s，50 Hz)
INTERP_VMAX = 0.4   # 插值峰值速度上限 (rad/s)
INTERP_AMAX = 0.8   # 插值峰值加速度上限 (rad/s²)
QUINTIC_VMAX = 1.875
QUINTIC_AMAX = 5.773502691896258


def _open_controller(transport, channel, baudrate):
    if transport == "serial":
        return Controller.from_dm_serial(channel, baudrate)
    if transport == "pcan":
        return Controller(channel)
    raise ValueError(f"不支持的通信方式: {transport}")


def _has_mit_joint(handle):
    return any(handle.motors[i + 1].use_mode == "MIT" for i in range(6))


def _current_q6(handle):
    return np.array([handle.motors[i + 1].state.pos for i in range(6)], dtype=float)


def _send_q(handle, q6, qd6=None):
    pos = [*q6[:6], 0.0]
    vel = [*qd6[:6], 0.0] if qd6 is not None else [0.0] * 7
    handle.move_to_joint_positions(positions=pos, velocity=vel)


def move_interp(handle, q_start, q_end, vmax=INTERP_VMAX, amax=INTERP_AMAX,
                dt=INTERP_DT, min_t=0.4):
    """RS 用五次多项式中间插值从 q_start 平滑过渡到 q_end（起止速度加速度为 0）。"""
    q0 = np.asarray(q_start, dtype=float).copy()
    q1 = np.asarray(q_end, dtype=float).copy()
    dq_span = q1 - q0
    delta = float(np.abs(dq_span).max())
    if delta < 1e-6:
        _send_q(handle, q1)
        return
    T = max(
        float(min_t),
        QUINTIC_VMAX * delta / max(vmax, 1e-3),
        float(np.sqrt(QUINTIC_AMAX * delta / max(amax, 1e-3))),
    )
    n_steps = max(2, int(np.ceil(T / dt)))
    t0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        s = step / n_steps
        s2 = s * s
        s3 = s2 * s
        scale = 10.0 * s3 - 15.0 * s3 * s + 6.0 * s3 * s2
        dscale = (30.0 * s2 - 60.0 * s3 + 30.0 * s3 * s) / T
        _send_q(handle, q0 + scale * dq_span, dscale * dq_span)
        remain = (t0 + step * dt) - time.perf_counter()
        if remain > 0.0:
            time.sleep(remain)


def settle(handle, pos, timeout=8.0, pos_tol=POS_TOL, v_tol=V_TOL,
           n_still=N_STILL, poll_dt=POLL_DT, step_tol=None):
    """持续发指令，直到连续 n_still 次「速度低且位置在容差内」；超时返回 False。

    若提供 step_tol（RS 用），额外要求相邻轮询位置变化 |q_now − q_prev| < step_tol，
    既放宽灵足速度反馈底噪、又保证机械臂确实停稳。
    """
    target = np.asarray(pos[:6], dtype=float)
    start = time.perf_counter()
    n = 0
    q_prev = None
    last_dq = np.zeros(6)
    last_err = np.zeros(6)
    last_step = 0.0
    while True:
        if time.perf_counter() - start > timeout:
            print(f"    [settle 超时] max|vel|={np.abs(last_dq).max():.4f}(<{v_tol}), "
                  f"max|err|={np.abs(last_err).max():.4f}(<{pos_tol})"
                  + (f", max|step|={last_step:.4f}(<{step_tol})" if step_tol else "")
                  + f" | vel={np.round(last_dq, 3)} err={np.round(last_err, 3)}")
            return False
        _send_q(handle, target)
        dq = np.array([handle.motors[i + 1].state.vel for i in range(6)])
        q_now = _current_q6(handle)
        err_vec = target - q_now
        step_ok = True
        if step_tol is not None:
            if q_prev is None:
                step_ok = False
                last_step = float("inf")
            else:
                last_step = float(np.abs(q_now - q_prev).max())
                step_ok = last_step < step_tol
        q_prev = q_now
        last_dq = dq
        last_err = err_vec
        ok_now = (
            float(np.abs(dq).max()) < v_tol
            and float(np.abs(err_vec).max()) < pos_tol
            and step_ok
        )
        n = n + 1 if ok_now else 0
        if n >= n_still:
            return True
        time.sleep(poll_dt)


def sample(handle, pos, n=N_FRAMES, dt=0.02):
    """稳定后连续采 n 帧，返回 (平均位置, 平均力矩, 力矩标准差)。"""
    target = np.asarray(pos[:6], dtype=float)
    buf_pos, buf_tau = [], []
    for _ in range(n):
        _send_q(handle, target)
        time.sleep(dt)
        buf_pos.append([handle.motors[i + 1].state.pos for i in range(6)])
        buf_tau.append([handle.motors[i + 1].state.torq for i in range(6)])
    return (np.mean(buf_pos, axis=0), np.mean(buf_tau, axis=0),
            np.std(buf_tau, axis=0))


def main():
    p = argparse.ArgumentParser(description="实机静态双向采集脚本（RS 自动启用平滑中间插值）")
    p.add_argument("--model", choices=list(MODELS), default="dm",
                   help="机械臂型号：dm（默认）或 rs")
    p.add_argument("--transport", choices=["serial", "pcan"], default=None,
                   help="通信方式：dm 支持 serial/pcan（默认 serial），rs 仅支持 pcan")
    p.add_argument("--channel", type=str, default=None,
                   help="通道名（默认 serial->COM16，pcan->can0）")
    p.add_argument("--baudrate", "--baud", dest="baudrate", type=int,
                   default=DEFAULT_BAUDRATE,
                   help=f"serial 波特率（默认 {DEFAULT_BAUDRATE}，仅 serial 生效）")
    p.add_argument("--plan", type=str, default=None,
                   help="实机位形计划 CSV（默认随 --model）")
    p.add_argument("--out", type=str, default=None,
                   help="输出 CSV 路径（默认 results/hardware_<model>/<model>_joint_angles.csv）")
    p.add_argument("--max-poses", type=int, default=MAX_POSES,
                   help=f"均匀抽样上限（0 表示采全部，默认 {MAX_POSES}）")
    p.add_argument("--vmax", type=float, default=INTERP_VMAX,
                   help=f"RS 中间插值峰值速度 (rad/s，默认 {INTERP_VMAX})")
    args = p.parse_args()

    cfg = MODELS[args.model]
    use_interp = cfg["interpolate"]
    transport = args.transport or cfg["default_transport"]
    if transport not in cfg["transports"]:
        raise SystemExit(
            f"错误：--model {args.model} 只支持 {cfg['transports']}，不支持 {transport}"
        )
    channel = args.channel or DEFAULT_CHANNELS[transport]
    baudrate = args.baudrate
    plan_path = Path(args.plan) if args.plan else cfg["plan"]
    out_path = Path(args.out) if args.out else cfg["out"]

    d = np.genfromtxt(plan_path, delimiter=",", names=True)
    order = np.atleast_1d(d["order"]).astype(int)
    q = np.column_stack([np.atleast_1d(d[f"q_{n}"]) for n in NAMES])[np.argsort(order)]
    if args.max_poses and len(q) > args.max_poses:
        idx_sub = np.linspace(0, len(q) - 1, args.max_poses, dtype=int)
        q = q[idx_sub]

    print(f"[采集] model={args.model} ({cfg['arm_version']}), "
          f"interp={'开' if use_interp else '关'}, "
          f"transport={transport}, channel={channel}, "
          f"plan={plan_path} ({len(q)} poses), out={out_path}")

    ctrl = _open_controller(transport, channel, baudrate)
    with reBotArm_handle(interface=ctrl, arm_version=cfg["arm_version"]) as handle:
        if handle.is_connected:
            for motor_can_id in list(range(1, 8)):
                print(f"Motor id {handle.motors[motor_can_id].motor_id}")
                print(f"Motor Use Modes:{handle.motors[motor_can_id].use_mode}")
            print("Controller is connected and ready.")
        else:
            raise SystemExit("Controller failed to connect.")

        is_rs = (args.model == "rs")
        is_mit = _has_mit_joint(handle)
        pos_tol = MIT_POS_TOL if (is_rs or is_mit) else POS_TOL
        pre_pos_tol = MIT_POS_TOL if (is_rs or is_mit) else PRE_POS_TOL
        target_v_tol = RS_V_TOL if is_rs else V_TOL
        pre_v_tol = RS_PRE_V_TOL if is_rs else PRE_V_TOL
        target_step_tol = RS_STEP_TOL if is_rs else None
        cur_q = _current_q6(handle)
        first_move = True

        def goto(target_q, is_first=False, vmax_cap=None):
            nonlocal cur_q
            if use_interp:
                v = args.vmax if vmax_cap is None else min(args.vmax, vmax_cap)
                move_interp(handle, cur_q, target_q, vmax=v,
                            min_t=3.0 if is_first else 0.4)
                cur_q = np.asarray(target_q, dtype=float)
            else:
                _send_q(handle, target_q)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp"] + NAMES + TAU_NAMES + DIR_NAMES)

                n_ok = 0
                for k, q_pos in enumerate(q):
                    # 一整对（s=+1 / −1 两侧）先攒着，两边都成功才一起写入；
                    # 任一侧失败就整对跳过，保证 CSV 里奇偶严格成对。
                    pair_rows = []
                    ok = True
                    for s in (+1.0, -1.0):
                        # 1) 预偏移位形（不记录，只用来定靠近方向）
                        pre = np.array(q_pos, dtype=float)
                        for i in range(6):
                            lo = handle.motors[i + 1].pos_min + MARGIN
                            hi = handle.motors[i + 1].pos_max - MARGIN
                            pre[i] = min(max(q_pos[i] + s * DELTA, lo), hi)

                        off = np.asarray(q_pos, dtype=float) - pre
                        if np.any(np.sign(off) != -s) or np.any(np.abs(off) < MIN_OFF):
                            print(f"k={k:03d} dir={-s:+.0f} 预偏移被限位夹平，跳过整对")
                            ok = False
                            break

                        goto(pre, is_first=first_move)
                        first_move = False
                        if not settle(handle, pre, pos_tol=pre_pos_tol,
                                      v_tol=pre_v_tol, n_still=PRE_N_STILL):
                            print(f"k={k:03d} dir={-s:+.0f} 预偏移未到位，跳过整对")
                            ok = False
                            break

                        # 2) 走到目标位形
                        goto(q_pos, vmax_cap=0.3)
                        if not settle(handle, q_pos, pos_tol=pos_tol,
                                      v_tol=target_v_tol, step_tol=target_step_tol):
                            print(f"k={k:03d} dir={-s:+.0f} 目标未稳定，跳过整对")
                            ok = False
                            break

                        # 3) 采样；靠近方向 = sign(目标 − 预偏移位形)
                        mean_pos, mean_tau, std_tau = sample(handle, q_pos)
                        direction = np.sign(off)
                        direction[direction == 0] = 1.0
                        pair_rows.append((mean_pos, mean_tau, std_tau, direction))

                    if not ok or len(pair_rows) != 2:
                        continue
                    for mean_pos, mean_tau, std_tau, direction in pair_rows:
                        writer.writerow(
                            [time.time(), *mean_pos, *mean_tau, *direction])
                    f.flush()
                    n_ok += 1
                    print(f"k={k:03d} 成对写入  tau_std="
                          f"{np.round(pair_rows[0][2], 3)} / "
                          f"{np.round(pair_rows[1][2], 3)}")
                print(f"[采集] 完成 {n_ok} 个位姿（{2 * n_ok} 条记录，严格成对）")
        except KeyboardInterrupt:
            print("\n[采集] 收到 Ctrl+C，准备回零...")
        finally:
            if use_interp:
                try:
                    move_interp(handle, _current_q6(handle), np.zeros(6),
                                vmax=min(args.vmax, 0.4), min_t=3.0)
                except KeyboardInterrupt:
                    pass
            else:
                time.sleep(3)
                _send_q(handle, np.zeros(6))
                time.sleep(10)
        print("finish")


if __name__ == "__main__":
    main()
