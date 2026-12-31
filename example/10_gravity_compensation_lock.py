#!/usr/bin/env python3
"""案例 10 · 使用与案例 9 相同的 RS 辨识、调参和回零，保留末端速度锁止。

    uv run python example/10_gravity_compensation_lock.py

默认连接真机并使能。加 --check-only 仅离线核对参数。
锁止速度取关节位置差分，经低通滤波和末端雅可比计算，不取电机速度。
STARTUP 平滑接管，LOCKED 保持位置并积分，FOLLOW 跟随实测姿态。
"""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import select
import sys
import time

import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from example import b601_guidance
from example.rs_guidance_stream import Cadence
from reBotArm_control_py.actuator import RebotArm, load_gravity_compensation_config
from reBotArm_control_py.controllers import GravityCompensation
from reBotArm_control_py.controllers.hand_guiding import PolicyIKHandGuiding
from reBotArm_control_py.kinematics import get_end_effector_frame_id, pad_q_for_model

LOG_DIR = Path(__file__).resolve().parents[1] / "logs/b601_gravity"

# 只使能以下关节；留空 [] 则全部使能。
# Only enable the listed joints; empty [] means all joints.
ENABLED_JOINTS: list[str] = []
# ENABLED_JOINTS: list[str] = ["joint1"]
# ENABLED_JOINTS: list[str] = ["joint1", "joint2"]


class VelocityLock:
    """State of one uninterrupted guiding interval. Never owns a motor writer."""

    def __init__(self, gravity_cfg, model, frame_id, direction=None):
        self._gc_model = model
        self._gc_data = model.createData()
        self._ee_frame_id = frame_id
        self._joint_direction = direction
        self._ki = float(gravity_cfg.get("ki", 1.0))
        self._integral_limit = float(gravity_cfg.get("integral_limit", 0.3))
        self._linear_release_threshold = float(
            gravity_cfg.get("linear_release_threshold", 0.04)
        )
        self._angular_release_threshold = float(
            gravity_cfg.get("angular_release_threshold", 0.08)
        )
        self._linear_lock_threshold = float(
            gravity_cfg.get("linear_lock_threshold", 0.02)
        )
        self._angular_lock_threshold = float(
            gravity_cfg.get("angular_lock_threshold", 0.04)
        )
        self._lock_settle_duration = float(
            gravity_cfg.get("lock_settle_duration", 0.15)
        )
        self._velocity_filter_time_constant = float(
            gravity_cfg.get("velocity_filter_time_constant", 0.03)
        )
        self._max_valid_sample_dt = float(
            gravity_cfg.get("max_valid_sample_dt", 0.1)
        )
        self.reset()

    def reset(self):
        self._q_target = self._q_previous = self._qd_filtered = None
        self._sample_time_previous = self._quiet_since = None
        self._integral = np.zeros(6)
        self._following = False
        self.status = "STARTUP"
        self.linear_speed = self.angular_speed = self.error_deg = 0.

    def _estimate_joint_velocity(
        self,
        q: np.ndarray,
        now: float,
        nominal_dt: float,
    ) -> tuple[np.ndarray, float]:
        """Estimate RS joint velocity from position samples and low-pass it."""
        if self._q_previous is None or self._sample_time_previous is None:
            self._q_previous = q.copy()
            self._sample_time_previous = now
            self._qd_filtered = np.zeros_like(q)
            return self._qd_filtered.copy(), nominal_dt

        sample_dt = now - self._sample_time_previous
        q_previous = self._q_previous
        self._q_previous = q.copy()
        self._sample_time_previous = now

        if sample_dt <= 0.0 or sample_dt > self._max_valid_sample_dt:
            self._qd_filtered = np.zeros_like(q)
            return self._qd_filtered.copy(), nominal_dt

        qd_raw = (q - q_previous) / sample_dt
        if self._qd_filtered is None:
            self._qd_filtered = qd_raw
        else:
            alpha = 1.0 - math.exp(
                -sample_dt / max(self._velocity_filter_time_constant, 1e-6)
            )
            self._qd_filtered += alpha * (qd_raw - self._qd_filtered)
        return self._qd_filtered.copy(), sample_dt

    def _end_effector_speed(
        self,
        q: np.ndarray,
        qd: np.ndarray,
    ) -> tuple[float, float]:
        model = self._gc_model
        data = self._gc_data
        direction = self._joint_direction
        q_for_model = q if direction is None else q * direction
        qd_for_model = qd if direction is None else qd * direction
        q_model = pad_q_for_model(model, q_for_model, len(q))
        qd_model = pad_q_for_model(model, qd_for_model, len(qd))

        pin.computeJointJacobians(model, data, q_model)
        pin.updateFramePlacements(model, data)
        jacobian = pin.getFrameJacobian(
            model,
            data,
            self._ee_frame_id,
            pin.ReferenceFrame.WORLD,
        )
        spatial_velocity = jacobian @ qd_model
        linear_speed = float(np.linalg.norm(spatial_velocity[:3]))
        angular_speed = float(np.linalg.norm(spatial_velocity[3:]))
        return linear_speed, angular_speed

    def _update_lock_target(
        self,
        q: np.ndarray,
        linear_speed: float,
        angular_speed: float,
        now: float,
    ) -> str:
        if self._q_target is None:
            self._q_target = q.copy()

        release = (
            linear_speed > self._linear_release_threshold
            or angular_speed > self._angular_release_threshold
        )
        quiet = (
            linear_speed < self._linear_lock_threshold
            and angular_speed < self._angular_lock_threshold
        )

        if not self._following and release:
            self._following = True
            self._quiet_since = None
            self._q_target = q.copy()
            self._integral.fill(0.0)

        if self._following:
            # While pushed, make the position loop transparent by following q.
            self._q_target = q.copy()
            self._integral.fill(0.0)
            if quiet:
                if self._quiet_since is None:
                    self._quiet_since = now
                elif now - self._quiet_since >= self._lock_settle_duration:
                    self._following = False
                    self._quiet_since = None
                    self._q_target = q.copy()
            else:
                self._quiet_since = None

        return "FOLLOW" if self._following else "LOCKED"

    def update(self, q, now, dt, q_hold, blend):
        qd, sample_dt = self._estimate_joint_velocity(q, now, dt)
        linear_speed, angular_speed = self._end_effector_speed(q, qd)
        if blend < 1.0:
            q_target = q.copy() if q_hold is None else q_hold + blend * (q - q_hold)
            self._q_target = q.copy()
            self._integral.fill(0.0)
            self._following = False
            self._quiet_since = None
            status = "STARTUP"
        else:
            status = self._update_lock_target(
                q,
                linear_speed,
                angular_speed,
                now,
            )
            q_target = self._q_target
            if status == "LOCKED":
                integral_dt = min(max(sample_dt, 0.0), 0.02)
                self._integral += self._ki * (q_target - q) * integral_dt
                np.clip(
                    self._integral,
                    -self._integral_limit,
                    self._integral_limit,
                    out=self._integral,
                )

        self.status = status
        self.linear_speed, self.angular_speed = linear_speed, angular_speed
        self.error_deg = float(np.rad2deg(np.max(np.abs(q_target - q))))
        return q_target, self._integral

    def summary(self):
        return (f"{self.status:<7} v={self.linear_speed:.4f}m/s  "
                f"w={self.angular_speed:.4f}rad/s  err={self.error_deg:.2f}deg")


class RSVelocityLock(PolicyIKHandGuiding):
    """The guide changes only the compliant target, gains and integral term."""

    def __init__(self, robot, *, identified_urdf, mit_profile=None):
        super().__init__(robot, identified_urdf=identified_urdf, mit_profile=mit_profile)
        cfg = load_gravity_compensation_config("velocity_lock")
        self.GUIDE_KP = float(cfg.get("kp", 8.))
        self.GUIDE_KD = float(cfg.get("kd", 1.))
        self.TRANSITION_S = float(cfg.get("transition_duration", .5))
        self.log_every = int(cfg.get("log_every", 20))
        self._scale = GravityCompensation._resolve_vector(cfg.get("tau_scale", 1.), 6, "tau_scale")
        values = np.r_[self.GUIDE_KP, self.GUIDE_KD, self.TRANSITION_S]
        if not np.isfinite(values).all() or (values < 0.).any() or not np.isfinite(self._scale).all():
            raise ValueError("Invalid gravity configuration")
        self.lock = VelocityLock(cfg, self._model, self._end_frame_id)

    def _reset(self, q):
        super()._reset(q)
        self._sends, self._updates = Cadence(), Cadence()
        self._lock_events = deque(maxlen=64)

    def _begin_guide(self, q):
        super()._begin_guide(q)
        self.lock.reset()
        self._sends.last = self._updates.last = None

    def _guide_sample(self, q):
        # The servo accumulates actual tick intervals, including 8/12 ms updates.
        target, integral = self.lock.update(q, self._elapsed, self.GUIDE_PERIOD,
                                            self._guide_origin, self._blend)
        tau = self.dynamics.gravity(q) * self._scale + integral
        now = time.monotonic()
        if self._updates.last is None or self.lock.status != self._lock_events[-1]["status"]:
            self._lock_events.append(dict(time_s=now - self._started_at, status=self.lock.status,
                                          linear_m_s=self.lock.linear_speed, angular_rad_s=self.lock.angular_speed,
                                          q_rad=q.tolist()))
        self._updates.record(now)
        return target, tau

    def _after_command(self, dt):
        super()._after_command(dt)
        if self._guide_origin is not None and self.support_reason is None:
            self._sends.record(time.monotonic())

    def guide_report(self):
        return dict(velocity_lock=dict(send=self._sends.report(), update=self._updates.report(),
                                       events=list(self._lock_events)))


class VelocityLockGravityCompensation(GravityCompensation):
    """Keep the original mode for an explicit subset or a non-RS configuration."""

    def __init__(self, robot: RebotArm) -> None:
        gravity_cfg = load_gravity_compensation_config("velocity_lock")
        super().__init__(
            robot,
            kp=float(gravity_cfg.get("kp", 8.0)),
            kd=float(gravity_cfg.get("kd", 1.0)),
            tau_scale=gravity_cfg.get("tau_scale", 1.0),
            transition_duration=float(
                gravity_cfg.get("transition_duration", 0.5)
            ),
            enabled_joints=ENABLED_JOINTS,
            log_every=int(gravity_cfg.get("log_every", 20)),
        )
        self._gravity_cfg = gravity_cfg

    def _resolve_params(self, n):
        super()._resolve_params(n)
        frame = self.rebotarm.end_effector_frame
        frame_id = self._gc_model.getFrameId(frame) if frame else get_end_effector_frame_id(self._gc_model)
        if frame_id >= self._gc_model.nframes:
            raise ValueError(f"End-effector frame not found: {frame}")
        self.lock = VelocityLock(self._gravity_cfg, self._gc_model, frame_id, self._joint_direction)

    def _loop_cb(self, robot, dt):
        q = self._positions()
        now = time.perf_counter()
        start = self._transition_started_at
        blend = self._transition_blend(0. if start is None else max(0., now - start))
        kp = self._hold_kp + blend * (self._compliant_kp - self._hold_kp)
        kd = self._hold_kd + blend * (self._compliant_kd - self._hold_kd)
        target, integral = self.lock.update(q, now, dt, self._transition_q_hold, blend)
        self._last_tau_g = self._gravity_comp_torque(q)
        self._send(target, np.zeros(6), kp, kd, self._last_tau_g + integral)
        self._counter += 1
        if self._log_every > 0 and self._counter % self._log_every == 0:
            print(self.lock.summary())


def make_controller():
    if not ENABLED_JOINTS:
        ctrl = b601_guidance.make_guided(RSVelocityLock)
        if ctrl is not None:
            lock = ctrl.lock
            print(f"释放 {lock._linear_release_threshold:g} m/s 或 {lock._angular_release_threshold:g} rad/s"
                  f" · 重新锁止 {lock._linear_lock_threshold:g} m/s 和 {lock._angular_lock_threshold:g} rad/s"
                  f" 以下持续 {lock._lock_settle_duration:g} s", flush=True)
            return ctrl
    print(f"原版速度锁止 · 使能关节 {ENABLED_JOINTS or '全部'}", flush=True)
    return VelocityLockGravityCompensation(RebotArm())


def interact(ctrl):
    ctrl.set_hand_guiding(True)
    print("速度锁止 · 推动时跟随，停稳后锁住 · state 看状态 · q 或 Ctrl+C 尝试回零", flush=True)
    interval = ctrl.log_every / ctrl.rebotarm.rate if ctrl.log_every > 0 else .25
    last_support = None
    while True:
        ctrl.check_operator_session()
        reason = ctrl.support_reason
        if reason != last_support:
            print(f"{reason}，仅重力支撑和阻尼，请托稳。" if reason else "已恢复速度锁止。", flush=True)
            last_support = reason
        if select.select([sys.stdin], [], [], min(.25, interval))[0]:
            line = sys.stdin.readline()
            cmd = line.strip().lower()
            if not line or cmd in {"q", "quit", "exit"}:
                return cmd or "EOF"
            if cmd != "state":
                print("请输入 state 或 q", flush=True)
                continue
        elif ctrl.log_every <= 0 or reason:
            continue
        with ctrl._changed:
            status = ctrl.support_reason or ctrl.lock.summary()
            tau = ctrl.get_gravity_torques()
        print(status + "  tau=" + "  ".join(f"{v:+.3f}" for v in tau) + " N·m", flush=True)


def run_guided(ctrl):
    b601_guidance.run_guided(ctrl, interact, LOG_DIR, 10, guide_report=ctrl.guide_report)


def main(argv=()):
    return b601_guidance.main(argv, __doc__, make_controller, run_guided)


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        print("已中断，未确认回零。", file=sys.stderr)
        raise SystemExit(130)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"未完成，{exc}", file=sys.stderr)
        raise SystemExit(1)
