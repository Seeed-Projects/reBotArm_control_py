"""Common runner for the PolicyIK-style B601 orbit and straight-edge examples."""
import argparse
from collections import deque
import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np
import pinocchio as pin

from example.b601_exit import disconnect, operator_home
from example.b601_interactive import local_pair, profile_rate
from example.b601_paths import orbit_steps, rectangle_steps
from reBotArm_control_py.actuator import RebotArm, load_cfg
from reBotArm_control_py.controllers.measured_motion import MeasuredMotion, RSArrivalSpeed
from reBotArm_control_py.controllers.b601 import parking_pose
from reBotArm_control_py.kinematics import pad_q_for_model
from reBotArm_control_py.trajectory import MotionLimits, track_trajectory
from reBotArm_control_py.trajectory.smooth import Reference
from reBotArm_control_py.trajectory.stream import ARRIVAL_SPEED, HOME_DWELL


class DrawingController(MeasuredMotion):
    """One command per continuous orbit. The SDK owns all checks and writes."""
    recorder = None
    advance = None

    def _reset(self, q):
        super()._reset(q)
        self._prepared_steps = {}
        self._prepared_home = None
        self.reused_paths = 0

    @staticmethod
    def _matches_start(path, start):
        return (np.array_equal(path.controls[0, 0], start.q)
                and not np.any(start.v) and not np.any(start.a))

    def submit_step(self, step):
        path = self._prepared_steps.get(step)
        if path is None:
            return step.submit(self)

        def build(planner, start):
            # Repeated rounds may enter a plane from a different IK branch.
            # Only splice at the identical stationary command, never by name.
            if self._matches_start(path, start):
                self.reused_paths += 1
                return path
            fresh = _PlanningOnly(planner, start.q, self._posvel_lead_s)
            step.submit(fresh)
            return fresh.path

        return self._submit(build, at_rest=True)

    def _plan_home(self, planner, start, parking, limits):
        path = self._prepared_home
        if (path is not None and self._matches_start(path, start)
                and np.array_equal(parking, path.goal) and np.array_equal(limits[0], path.speed_limit)):
            self.reused_paths += 1
            return path
        return super()._plan_home(planner, start, parking, limits)

    def follow_orbit(self, step):
        def make(planner, start):
            orbit = step.orbit

            def pose_at(u):
                return orbit.pose(step.xyz, step.rpy, orbit.turns(u))

            # A full loop and its entry/exit share one time law. The IK
            # samples are never sent individually or timed with sleep().
            fractions = orbit.sample_fractions()
            n = orbit.intervals if fractions is None else len(fractions) - 1
            return planner.curve(start, pose_at, n, .1, tracker=track_trajectory, fractions=fractions)
        return self._submit(make, at_rest=True)

    def _after_command(self, dt):
        if self.recorder is not None and not self._fault:
            self.recorder.tick(self, dt)

    def wait_until_idle(self, timeout=None):
        if self.advance is None:
            if timeout is not None and (not np.isfinite(timeout) or timeout <= 0.):
                return super().wait_until_idle(timeout)
            deadline = None if timeout is None else time.monotonic() + timeout
            # Spend the existing stationary confirmation window processing
            # the bulk of this edge's log, off the servo and out of travel.
            prepare = (deadline is None and self.recorder is not None
                       and self.recorder.step in self._prepared_steps)
            while True:
                poll = .05 if prepare else 5.
                interval = poll if deadline is None else max(0., min(poll, deadline - time.monotonic()))
                if super().wait_until_idle(interval):
                    return True
                with self._changed:
                    if not self._session_ok() or self._cancelled:
                        return False
                    if not self._moving:
                        return True
                    if deadline is not None and time.monotonic() >= deadline:
                        return False
                    if not self._stream.at_endpoint:
                        continue
                    measured = self._last_q.copy()
                    error = self._q_target - measured
                    speed = np.max(np.abs(self._arrival_v))
                    goal = self._goal_pose
                if prepare:
                    prepare = False
                    self.recorder.write_batch(self._yield_to_servo)
                    continue
                if self.recorder is not None and goal is not None:
                    tcp = self.recorder.pose(measured)
                    mm = np.linalg.norm(tcp.translation - goal.translation) * 1000.
                    deg = np.rad2deg(np.linalg.norm(pin.log3(goal.rotation.T @ tcp.rotation)))
                    j = np.argmax(abs(error))
                    print(f"  等待反馈稳定  TCP {mm:.2f} mm / {deg:.2f}°  "
                          f"J{j+1} 偏差 {error[j]:+.5f} rad  最大滤波速度 {speed:.3f} rad/s", flush=True)
        # The simulator uses a manual clock, including during safe_home().
        elapsed = 0.
        while self.is_moving() and (timeout is None or elapsed < timeout):
            self.advance()
            elapsed += self._period
        return super().wait_until_idle(0.)

    def preview(self, steps, start=None, *, home=True, reuse=False):
        """Compile the full first cycle without installing a reference."""
        self._prepared_steps = {}
        self._prepared_home = None
        self._prepare_geometry()
        if start is None:
            with self._changed:
                start = self._stream.ref.q.copy()
        else:
            # --start-deg represents encoders, so mirror the controller's
            # measured-to-command transition at the folded J2/J3 stops.
            measured = self._checked_measurement(start)
            start = self._initial_reference(measured)
            if not np.array_equal(start, measured):
                if not self._guard.edge_clear(measured, start):
                    raise ValueError("接管路径发生碰撞")
                print(f"接管参考角 {np.round(np.rad2deg(start), 4).tolist()} °", flush=True)
        preview = _PlanningOnly(self._planner, start, self._posvel_lead_s)
        checked = {}
        for step in steps:
            try:
                step.submit(preview)
            except ValueError as exc:
                raise ValueError(f"{step.name} 规划失败，{exc}") from exc
            path = preview.path
            if reuse:
                checked[step] = path
            print(f"  {step.name:<13} {path.duration:6.2f} s   "
                  f"峰速 {np.rad2deg(path.peak_speed):5.1f} °/s   {len(path.widths)} 段", flush=True)
        park = None
        if home:
            limits = (np.minimum(.5, self._limits[0]), *self._limits[1:])
            park = self._planner.joints(preview.ref, [parking_pose(self.dynamics.variant, .01)],
                                        limits=limits, detour=True)
            print(f"  HOME          {park.duration:6.2f} s   正常结束回零", flush=True)
        # Publish only a complete preview for this controller session.
        if reuse:
            self._prepared_steps = checked
            self._prepared_home = park
        return park.duration if park is not None else 0.


class _PlanningOnly(DrawingController):
    """Use exactly the live command builders on a private reference, without I/O."""
    def __init__(self, planner, q, lead):
        planner.checker.validate(q)
        self.planner = planner
        self.ref = Reference.rest(q)
        self._posvel_lead_s = lead

    def _submit(self, build, **kwargs):
        self.path = build(self.planner, self.ref)
        self.ref = Reference.rest(self.path.goal)
        return True


class Recorder:
    """Copy decimated samples, then calculate FK and write CSV outside the servo."""
    def __init__(self, ctrl, sim, file):
        self.sim = sim
        self.model, self.frame = ctrl._model, ctrl._end_frame_id
        self.data = self.model.createData()
        self.rows = deque()
        self.file = file
        self.profile = (ctrl.dynamics.variant, ctrl._arm_control_mode, ctrl.rebotarm.rate)
        self.time, self.next_time = 0., 0.
        self.step = "HOLD"
        self.cycle = 0
        self.cancelled_step = None
        self._errors, self._deviations = [], []
        self._stopped_at = self._last_hold = self._confirmed_at = None
        self._last_path = None
        self._at_endpoint = False
        self.writer = csv.writer(file) if file else None
        if file:
            self.writer.writerow(
                ["t_s", "step"] + [f"{key}_{i}" for key in ("q_ref", "q_meas", "dq", "tau") for i in range(1, 7)]
                + ["cycle", "phase", "period_s", "age_ms", "ref_x_mm", "ref_y_mm", "ref_z_mm",
                   "x_mm", "y_mm", "z_mm", "tracking_mm", "rotation_deg", "shape_mm",
                   "arm", "mode", "rate_hz", "arrival_speed_rad_s", "joint_error_rad",
                   "arrival_dwell_s", "trim_frozen", "j1_ff_nm", "j1_trim_nm", "j1_damping_nm",
                   "j1_mit_tau_nm", "j1_error_rate_rad_s", "j1_damping_gain_nm_s_rad"] +
                ([f"{key}_{j}" for key in ("friction_nm", "ripple_nm", "host_kd_nm", "ripple_guard")
                  for j in range(1, 7)] if ctrl._drive is not None else []) +
                ([f"sim_q_{i}" for i in range(1, 7)] +
                 ["sim_x_mm", "sim_y_mm", "sim_z_mm", "sim_shape_mm", "sim_clipped"] if sim is not None else []))
            file.flush()

    def tick(self, ctrl, dt):
        self.time += dt
        # Preserve both motion boundaries and the final write even when the
        # next checked edge starts before the next 100 Hz sample is due.
        stream = ctrl._stream
        endpoint = stream.at_endpoint
        if (self.time < self.next_time and self._last_path is stream.path
                and self._at_endpoint == endpoint and not (ctrl._moving and stream.path is None)):
            return
        self._last_path, self._at_endpoint = stream.path, endpoint
        self.next_time = (int(self.time * 100.) + 1) / 100.
        with ctrl._changed:
            stream = ctrl._stream
            step = self.step if stream.path is not None else "HOLD"
            phase = stream.phase / stream.path.duration if stream.path is not None else 1.
            base = ctrl._trim.base
            arrival = (np.max(abs(ctrl._arrival_v)), np.max(abs(ctrl._q_target - ctrl._last_q)),
                       stream.dwell, int(ctrl._trim.frozen),
                       ctrl._mit_feedforward[0] if ctrl._mit_feedforward is not None else None,
                       ctrl._trim._trim[0] if ctrl._mit_command is not None else None,
                       base.damping if base is not None else None,
                       ctrl._mit_command[0] if ctrl._mit_command is not None else None,
                       base.rate if base is not None else None,
                       base.gain if base is not None else None)
            if ctrl._drive is not None:
                drive = ctrl._drive
                arrival += (*drive.friction, *drive.ripple, *drive.damping, *drive.guard.scale)
        if self.sim is None:
            group = ctrl._arm_group
            vel = getattr(group, "motion_feedback_velocity", None)
            tau = getattr(group, "motion_feedback_torque", None)
            age = getattr(group, "motion_feedback_age", None)
            truth = None
        else:
            vel, tau = self.sim.feedback[1], self.sim.applied.copy()
            age = self.sim.feedback_age
            truth = (self.sim.data.qpos.copy(), self.sim.clipped)
        self.rows.append((self.time, step, self.cycle, phase, dt, age,
                          ctrl._q_target.copy(), ctrl._last_q.copy(), vel, tau, truth, arrival))

    def pose(self, q):
        pin.framesForwardKinematics(self.model, self.data, pad_q_for_model(self.model, q, 6))
        return self.data.oMf[self.frame].copy()

    def mark_home(self):
        self.step = "HOME"

    def write_batch(self, checkpoint=None):
        """Drain a snapshot. Keep the running summary until the step completes."""
        # One producer appends from the servo. Only consume the current batch,
        # leaving samples taken during FK and file writes for the next flush.
        for i in range(len(self.rows)):
            if checkpoint is not None and i % 4 == 0:
                checkpoint()
            t, step, cycle, phase, dt, age, target, q, vel, tau, truth, arrival = self.rows.popleft()
            ref, actual = self.pose(target), self.pose(q)
            error = float(np.linalg.norm(actual.translation - ref.translation) * 1000.)
            angle = np.rad2deg(np.linalg.norm(pin.log3(ref.rotation.T @ actual.rotation)))
            name = step if isinstance(step, str) else step.name
            shape = None if isinstance(step, str) else step.deviation(actual.translation, phase)
            if shape is not None:
                shape *= 1000.
                self._deviations.append(shape)
            if phase < 1.:
                self._errors.append(error)
            elif name != "HOLD":
                if self._stopped_at is None:
                    self._stopped_at = t
                self._last_hold = t
            elif self._stopped_at is not None and self._confirmed_at is None and arrival[2] > 0.:
                self._confirmed_at = t
            if self.writer:
                sim_data = []
                if truth is not None:
                    joints, clipped = truth
                    xyz = self.pose(joints).translation.copy()
                    dev = None if isinstance(step, str) else step.deviation(xyz, phase)
                    sim_data = [*joints, *(1000.*xyz), None if dev is None else 1000.*dev, int(clipped)]
                self.writer.writerow([t, name, *target, *q, *(vel if vel is not None else [None]*6),
                                      *(tau if tau is not None else [None]*6), cycle, phase, dt,
                                      None if age is None else 1000.*np.max(age),
                                      *(1000.*ref.translation), *(1000.*actual.translation), error, angle,
                                      shape, *self.profile, *arrival, *sim_data])
        if self.writer:
            self.file.flush()

    def flush(self, checkpoint=None):
        self.write_batch(checkpoint)
        errors, deviations = self._errors, self._deviations
        stopped_at, last_hold = self._stopped_at, self._confirmed_at or self._last_hold
        self._errors, self._deviations = [], []
        self._stopped_at = self._last_hold = self._confirmed_at = None
        report = ""
        if errors:
            report += f"  跟踪 RMS {np.sqrt(np.mean(np.square(errors))):.3f} mm"
        if deviations:
            report += f"  最大几何偏差 {max(deviations):.3f} mm"
        if stopped_at is not None:
            report += f"  到位等待约 {last_hold - stopped_at:.2f} s"
        return report


def run_cycle(ctrl, steps, cycle, timeout):
    log = ctrl.recorder
    log.cycle = cycle
    for step in steps:
        log.step = step
        print(f"第 {cycle} 轮  {step.name}", end="", flush=True)
        if not ctrl.submit_step(step) or not ctrl.wait_until_idle(timeout):
            reason = ctrl.last_error or ctrl.rebotarm.temperature_stop_reason or "等待到位超时"
            raise RuntimeError(f"{step.name} 未完成，{reason}")
        log.step = "HOLD"
        print(f"  到位{log.flush(ctrl._yield_to_servo)}", flush=True)


def execute(ctrl, args, factory, sim, file):
    steps = list(factory(args))
    if not args.real:
        park_time = ctrl.preview(steps, np.deg2rad(args.start_deg), home=args.home)
        if not args.sim:
            print("离线规划通过。未连接设备。")
            return

    log = Recorder(ctrl, sim, file)
    ctrl.recorder = log
    if sim is not None:
        ctrl.advance = sim.step
    try:
        ctrl.start()
        try:
            if args.real:
                print("已接管。按当前反馈预演整轮，尚未提交图形运动。", flush=True)
                park_time = ctrl.preview(steps, home=args.home, reuse=factory is rectangle_steps)
            cycle = 0
            while not args.cycles or cycle < args.cycles:
                cycle += 1
                run_cycle(ctrl, steps if cycle == 1 else factory(args, repeat=True), cycle, args.timeout)
            if args.home:
                log.mark_home()
                print("图形已完成，正在回零。", flush=True)
        except KeyboardInterrupt:
            log.cancelled_step = getattr(log.step, "name", log.step)
            if args.real and args.home and ctrl.operator_return:
                operator_home(ctrl, cancelled=True, on_home=log.mark_home)
            raise
        if args.home:
            if args.real and ctrl.operator_return:
                operator_home(ctrl)
            else:
                ctrl.safe_home(timeout=park_time + 15.)
        if not ctrl.wait_until_idle(0.) or ctrl.last_error:
            raise RuntimeError(ctrl.last_error or ctrl.rebotarm.temperature_stop_reason or "控制循环已停止")
    finally:
        try:
            disconnect(ctrl)
        finally:
            log.flush()
    fault = ctrl.last_error or ctrl.rebotarm.temperature_stop_reason or getattr(ctrl.rebotarm, "control_loop_error", None)
    if fault:
        raise RuntimeError(fault)
    print("完成，控制器已退出。", flush=True)


def positive(value):
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("请输入正的有限数")
    return number


def options(kind, argv):
    circle = kind == "orbit"
    title = "14 · 定姿画圆 / 定尖绕点" if circle else "15 · 笛卡尔直线画矩形"
    parser = argparse.ArgumentParser(description=title + "。默认只离线检查，只有 --real 会连接并使能。",
                                     allow_abbrev=False, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check-only", action="store_true", help="只做离线 IK、样条、行程与碰撞检查")
    action.add_argument("--sim", action="store_true", help="运行 MuJoCo 闭环仿真，不接设备")
    action.add_argument("--real", action="store_true", help="实际连接、使能并自动运动，先确认机型、急停、支撑及净空")
    machine = parser.add_mutually_exclusive_group()
    machine.add_argument("--arm", choices=("rs", "dm"), help="选择 control_py 机型，无需修改全局 YAML")
    machine.add_argument("--config", help="control_py 的硬件 YAML 文件，如 rebotarm_dm.yaml")
    parser.add_argument("--control-mode", choices=("mit", "posvel"), help="省略则按机型配置")
    parser.add_argument("--rate", type=positive, help="伺服频率 Hz。自动加载时沿用调参频率，否则按机型或 --config")
    parser.add_argument("--no-local-pair", action="store_true",
                        help="跳过 RS MIT 默认的 calibration/rs/interactive.yaml，仍可手动指定辨识和调参文件")
    parser.add_argument("--identified-urdf", type=Path, help="本机 Hopcan URDF 或案例 13 的 RS 扩展 URDF，仅 MIT")
    parser.add_argument("--identified-npz", type=Path, help="静态或配套的两阶段 NPZ，仅 MIT")
    parser.add_argument("--mit-profile", type=Path, help="14_mit_autotune 生成的 YAML，配合对应的 --identified-urdf")
    parser.add_argument("--policyik-full", action="store_true",
                        help=("本仓库执行 PolicyIK 12 的定尖四段、YZ 和 XY 画圆" if circle else
                              "本仓库执行 PolicyIK 15 的正面和水平面两个正方形") +
                             "，可显式覆盖图形参数。RS MIT 默认与案例 7、8 共用本机参数")
    parser.add_argument("--planes", nargs="+", choices=("front", "base"),
                        help="默认 front (YZ)，--policyik-full 默认 front base (YZ → XY)")
    parser.add_argument("--cycles", type=int, default=1, help="整组执行次数，0 循环至中断")
    parser.add_argument("--max-joint-speed-deg-s", "--speed", type=positive, default=45. if circle else 40.,
                        help="关节规划速度上限，单位 °/s")
    parser.add_argument("--timeout", type=positive, help="除回零外每段最长等待秒数，省略则等到反馈到位或故障")
    parser.add_argument("--start-deg", nargs=6, type=float, metavar="DEG", help="仅离线可选的六轴起始角，默认全零")
    parser.add_argument("--no-home", dest="home", action="store_false", help="正常结束也跳过回零，原地失能断开")
    parser.add_argument("--log-csv", type=Path, help="记录约 100 Hz 反馈。真机默认自动保存至 logs/b601_shapes/")
    if circle:
        parser.add_argument("--mode", choices=("circle", "pivot", "both"),
                            help="定姿画圆、定尖圆锥及三轴摆动、两者依次执行。默认 circle，--policyik-full 默认 both")
        parser.add_argument("--point", nargs=3, type=float, default=(.30, 0., .30), help="中心 XYZ，单位 m")
        parser.add_argument("--center-rpy-deg", nargs=3, type=float, default=(0., 25., 0.), help="基准 RPY，单位 °")
        parser.add_argument("--loops", type=int, default=2, help="每个图形的连续圈数")
        parser.add_argument("--radius", type=positive, default=.06, help="圆半径，单位 m")
        parser.add_argument("--tilt-deg", type=positive, default=25., help="圆锥、俯仰和偏航幅度，单位 °")
        parser.add_argument("--roll-deg", type=positive, default=50., help="滚转幅度，单位 °")
        parser.add_argument("--samples-per-loop", type=int, default=48,
                            help="圆锥和圆每圈采样数，最少 16。--policyik-full 的单轴摆动固定每周期 36 点")
    else:
        parser.add_argument("--side", type=positive, default=.16, help="正方形边长，单位 m")
        parser.add_argument("--width", type=positive, help="矩形沿 Y 的宽度，单位 m，覆盖 --side")
        parser.add_argument("--height", type=positive, help="矩形沿 Z 或 X 的高度，单位 m，覆盖 --side")
        for plane, center, rpy in [("front", (.3, 0., .36), (0., 0., 0.)), ("base", (.28, 0., .08), (0., 90., 0.))]:
            parser.add_argument(f"--{plane}-center", nargs=3, type=float, default=center, help="中心 XYZ，单位 m")
            parser.add_argument(f"--{plane}-rpy-deg", nargs=3, type=float, default=rpy, help="固定 RPY，单位 °")

    args = parser.parse_args(argv)
    if args.planes is None:
        args.planes = ["front", "base"] if args.policyik_full else ["front"]
    if circle and args.mode is None:
        args.mode = "both" if args.policyik_full else "circle"
    if args.real and not (args.arm or args.config):
        parser.error("真机请明确选择 --arm rs、--arm dm 或 --config")
    if args.real and args.start_deg is not None:
        parser.error("真机从电机反馈接管，--start-deg 仅用于离线预演")
    if args.start_deg is None:
        args.start_deg = [0.] * 6
    if args.cycles < 0:
        parser.error("--cycles 不能为负数")
    if not (args.sim or args.real) and args.log_csv:
        parser.error("只有 --sim 或 --real 能记录反馈")
    if circle:
        if args.loops < 1 or args.samples_per_loop < 1:
            parser.error("圈数与采样数必须为正整数")
        if args.samples_per_loop < 16:
            print("为保留环形路径，自动细分至每圈至少 16 段。")
            args.samples_per_loop = 16
        coords = [args.point, args.center_rpy_deg]
    else:
        args.width = args.width or args.side
        args.height = args.height or args.side
        coords = [args.front_center, args.base_center, args.front_rpy_deg, args.base_rpy_deg]
    if not np.isfinite(coords).all() or not np.isfinite(args.start_deg).all():
        parser.error("位姿必须为有限数")
    return args


def save_status(ctrl, args, error):
    """Persist the outcome after disconnect, including failures before the first feedback row."""
    path = args.log_csv.with_suffix(".status.json")
    step = ctrl.recorder.step if ctrl.recorder is not None else "START"
    result = {
        "ended": datetime.now().isoformat(timespec="seconds"),
        "result": "completed" if error is None else "interrupted" if isinstance(error, KeyboardInterrupt) else "error",
        "reason": None if error is None else str(error) or type(error).__name__,
        "step": getattr(step, "name", step),
        "cancelled_step": ctrl.recorder.cancelled_step if ctrl.recorder is not None else None,
        "reused_paths": ctrl.reused_paths,
        "home_confirmed": ctrl.home_confirmed if ctrl._trim.feedback_hold and args.home else None,
        "home_attempts": ctrl.home_attempts, "home_issue": ctrl.home_issue,
        "home_joint_rad": .01 if ctrl._trim.feedback_hold and args.home else None,
        "home_speed_rad_s": ARRIVAL_SPEED if ctrl._trim.feedback_hold and args.home else None,
        "home_dwell_s": HOME_DWELL if ctrl._trim.feedback_hold and args.home else None,
        "arm": ctrl.dynamics.variant, "mode": ctrl._arm_control_mode, "rate_hz": ctrl.rebotarm.rate,
        "urdf_kind": ctrl.dynamics.urdf_kind, "urdf_sha256": ctrl.dynamics.urdf_sha256,
        "npz_sha256": ctrl.dynamics.npz_sha256, "arrival_joint_rad": ctrl._arrival_joint_tolerance(),
        "rs_feedback_hold": ctrl._trim.feedback_hold,
        "mit_profile_sha256": ctrl.mit_profile_sha256,
        "tuned_mit": asdict(ctrl._drive.profile) if ctrl._drive is not None else None,
        "ripple_muted": ctrl._drive.guard.muted.tolist() if ctrl._drive is not None else None,
        "options": vars(args),
    }
    try:
        with path.open("x", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2, default=str)
        print(f"运行结果 {path}", flush=True)
    except OSError as exc:
        print(f"未保存运行结果，{exc}", file=sys.stderr)


def _apply_local_pair(args, cfg, mode):
    # A manual selection is self-contained. Never mix in a different run's gains.
    if args.no_local_pair or any(value is not None for value in (
            args.identified_urdf, args.identified_npz, args.mit_profile)):
        return
    args.identified_urdf, args.mit_profile = local_pair(dict(cfg, arm_control_mode=mode))
    if args.mit_profile is not None and args.rate is None:
        args.rate = profile_rate(args.mit_profile)


def run(kind, args):
    config = args.config
    if args.arm:
        config = f"rebotarm_{args.arm}.yaml"
    elif config and Path(config).is_file():
        config = str(Path(config).resolve())
    cfg = load_cfg(config)
    arm = {"gripper_end": "rs", "end_link": "dm"}.get(cfg["end_effector_frame"])
    if arm is None or (args.arm and args.arm != arm):
        raise ValueError("请使用匹配机型的 control_py B601 配置")
    mode = args.control_mode or cfg["arm_control_mode"]
    # Resolve once for planning, execution, startup output and the status file.
    _apply_local_pair(args, cfg, mode)
    rate = args.rate or (cfg["rate"] if args.config else {"rs": 250., "dm": 200.}[arm])
    sim = None
    if args.sim:
        from reBotArm_control_py.simulation.plant import SimulatedArm, SimulationOptions
        options = SimulationOptions(rate_hz=rate, delay_steps=round(.004 * rate))
        sim = SimulatedArm(arm, np.deg2rad(args.start_deg), hw_yaml=config, options=options)
    robot = sim if args.sim else RebotArm(config, rate=rate)
    ctrl = DrawingController(robot, arm_control_mode=mode,
                             limits=MotionLimits(velocity=np.deg2rad(args.max_joint_speed_deg_s)),
                             identified_urdf=args.identified_urdf, identified_npz=args.identified_npz,
                             mit_profile=args.mit_profile)
    label = "真机" if args.real else "MuJoCo" if args.sim else "仅离线规划"
    print(f"{label}  B601-{arm.upper()}  {mode.upper()}  {robot.rate:g} Hz   "
          f"关节峰速上限 {args.max_joint_speed_deg_s:g} °/s   {cfg['end_effector_frame']}", flush=True)
    if args.policyik_full:
        print(f"PolicyIK 案例 {12 if kind == 'orbit' else 15} 轨迹预设 · reBotArm_control_py 规划与控制", flush=True)
    if ctrl._trim.feedback_hold:
        print("RS J1 低速阻尼 · 按实测到位确认（0.16 s）", flush=True)
        if args.home:
            print(f"HOME 六轴零位 ±0.01 rad · 速度 ≤{ARRIVAL_SPEED:g} rad/s · 连续 {HOME_DWELL:.2f} s",
                  flush=True)
    if args.identified_urdf:
        print(f"动力学 {ctrl.dynamics.urdf_kind}  {args.identified_urdf}  "
              f"SHA256 {ctrl.dynamics.urdf_sha256[:12]}", flush=True)
    if ctrl._drive is not None:
        p = ctrl._drive.profile
        print(f"MIT 调参 {args.mit_profile}  SHA256 {ctrl.mit_profile_sha256[:12]}\n"
              f"Kp {p.kp}  Kd {p.kd}\n摩擦倍率 {p.friction_scale}\n"
              f"齿槽倍率 {p.ripple_scale}  提前量 {p.ripple_lead_s} s", flush=True)
    if args.identified_npz:
        print(f"辨识参数 {args.identified_npz}  SHA256 {ctrl.dynamics.npz_sha256[:12]}", flush=True)
    if not args.identified_npz and not args.identified_urdf:
        print("动力学采用标称模型。" if mode == "mit" else "POS_VEL 无外部力矩前馈。", flush=True)
    planes = " → ".join("YZ" if p == "front" else "XY" for p in args.planes)
    if kind == "orbit":
        print(f"{args.mode}   中心 {list(args.point)} m   RPY {list(args.center_rpy_deg)}°   "
              f"{args.loops} 圈", flush=True)
        if args.mode in ("pivot", "both"):
            print(f"定尖圆锥 / 俯仰 / 偏航 {args.tilt_deg:g}°   滚转 {args.roll_deg:g}°", flush=True)
        if args.mode in ("circle", "both"):
            print(f"{planes}   半径 {args.radius*1000:g} mm", flush=True)
    else:
        print(f"{planes}   矩形 {args.width*1000:g} × {args.height*1000:g} mm", flush=True)
        for plane in args.planes:
            print(f"{plane}   中心 {list(getattr(args, plane + '_center'))} m   "
                  f"RPY {list(getattr(args, plane + '_rpy_deg'))}°", flush=True)
    if args.real:
        print(f"连接 {cfg['channel']}，使能并执行运动。"
              + ("正常结束回零。" if args.home else "正常结束原地失能。")
              + ("画图时 Ctrl+C 取消并尝试回零，回零中 Ctrl+C 请求保持。"
                 if args.home and ctrl._trim.feedback_hold else "中断跳过自动回零。")
              + "故障不追加回零。备好独立支撑和硬件急停。", flush=True)
        if args.log_csv is None:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            args.log_csv = Path("logs/b601_shapes") / f"{stamp}-{arm}-{mode}-{kind}.csv"
    else:
        print(f"离线初始关节角 {args.start_deg} °", flush=True)
    factory = orbit_steps if kind == "orbit" else rectangle_steps
    if args.log_csv:
        args.log_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.log_csv.open("x", newline="", encoding="utf-8") as file:
            print(f"反馈记录 {args.log_csv}", flush=True)
            try:
                execute(ctrl, args, factory, sim, file)
            except BaseException as exc:
                if args.real:
                    save_status(ctrl, args, exc)
                raise
            if args.real:
                save_status(ctrl, args, None)
    else:
        execute(ctrl, args, factory, sim, None)


def main(kind, argv=None):
    args = options(kind, argv)
    try:
        run(kind, args)
    except KeyboardInterrupt as exc:
        print(f"\n{str(exc) or '已中断，回零未确认'}。请检查设备状态和支撑。", file=sys.stderr)
        return 130
    except (RuntimeError, ValueError, ImportError, OSError) as exc:
        print(f"未完成，{exc}", file=sys.stderr)
        return 1
    return 0
