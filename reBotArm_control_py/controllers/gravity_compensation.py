"""GravityCompensation — MIT 重力前馈控制器。

把 ``example/9_gravity_compensation.py`` 中已验证的控制律做成可复用 API，
供 demo 和外部工程（例如 Isaac Sim 关节镜像）共用同一套补偿。

控制律（MIT 模式）：
    arm 组: 当前位置闭环 + Pinocchio ``g(q)`` 前馈
    gripper 组: MIT 保持当前位置

与 ROS 包 ``hardware_manager.py`` 对齐的柔顺重力补偿参数:

- ``tau_scale``: 每关节重力补偿力矩缩放系数，用于补偿模型与真机的偏差。
- ``transition_duration``: 从刚性保持增益平滑淡入到柔顺增益的时间（秒），
  避免启动时刚度突变。
- ``joint_direction``: 每关节方向修正系数（+1 或 -1），用于关节正方向与
  URDF 不一致的情况。
- ``hold_kp`` / ``hold_kd``: 刚性保持增益，默认从 ``arm`` 组的 MIT 配置读取。

使用示例::

    from reBotArm_control_py.actuator import RebotArm
    from reBotArm_control_py.controllers import GravityCompensation

    rebotarm = RebotArm()
    ctrl = GravityCompensation(rebotarm)
    ctrl.start()
    # 循环外可读 rebotarm.arm.get_positions() / ctrl.last_tau_g
    ctrl.end()
"""

from __future__ import annotations

import time
from typing import Sequence
from pathlib import Path

import numpy as np

from ..actuator.rebotarm import FEEDBACK_TIMEOUT_S
from ..actuator import RebotArm
from ..dynamics import Compensation, MotionDynamics
from ..kinematics import load_robot_model, pad_q_for_model, get_end_effector_frame_id
from ..trajectory import MotionLimits
from ..trajectory.collision import CollisionChecker, RESOLUTION
from ..trajectory.smooth import Reference, plan_joints
from .b601 import StopBlend, feedback_bounds, parking_pose, validate_profile

DEFAULT_KP = 2.0
DEFAULT_KD = 1.0
DEFAULT_TAU_SCALE = 1.0
DEFAULT_TRANSITION_DURATION = 0.5
DEFAULT_JOINT_DIRECTION = 1.0


class GravityCompensation:
    """MIT 位置闭环 + 重力前馈。

    参数与 ``example/9_gravity_compensation.py`` 对齐：``kp=2.0``、``kd=1.0``，
    默认使用当前机型的官方重力模型。可显式指定 Hopcan 文件，仅取重力与偏置。
    """

    def __init__(
        self,
        rebotarm: RebotArm,
        *,
        kp: float = DEFAULT_KP,
        kd: float = DEFAULT_KD,
        enabled_joints: Sequence[str] | None = None,
        log_every: int = 0,
        tau_scale: float | Sequence[float] = DEFAULT_TAU_SCALE,
        transition_duration: float = DEFAULT_TRANSITION_DURATION,
        joint_direction: float | Sequence[float] = DEFAULT_JOINT_DIRECTION,
        hold_kp: float | Sequence[float] | None = None,
        hold_kd: float | Sequence[float] | None = None,
        identified_urdf: str | Path | None = None,
        identified_npz: str | Path | None = None,
        payload_kg: float = 0.,
        arm_control_mode: str | None = None,
    ) -> None:
        # This legacy class is MIT-only. New external torque options on a
        # POS_VEL profile require explicit MIT selection, just like end-pose IK.
        external = identified_urdf is not None or identified_npz is not None or payload_kg != 0.
        if (arm_control_mode not in (None, "mit") or
                (external and rebotarm.arm_control_mode != "mit" and arm_control_mode != "mit")):
            raise ValueError("GravityCompensation requires MIT. Select arm_control_mode='mit' explicitly")
        self._files = (identified_urdf, identified_npz)
        self._compensation = Compensation(payload_kg=payload_kg)
        self.rebotarm = rebotarm
        self._kp = float(kp)
        self._kd = float(kd)
        self._enabled_joints = list(enabled_joints) if enabled_joints else []
        self._log_every = int(log_every)
        self._counter = 0
        self._running = False
        self._last_tau_g = np.zeros(0, dtype=np.float64)

        self._tau_scale_raw = tau_scale
        self._joint_direction_raw = joint_direction
        self._transition_duration = float(transition_duration)
        self._hold_kp_raw = hold_kp
        self._hold_kd_raw = hold_kd

        # Resolved to per-joint arrays in start(), once arm joint count is known.
        self._tau_scale: np.ndarray | None = None
        self._joint_direction: np.ndarray | None = None
        self._compliant_kp: np.ndarray | None = None
        self._compliant_kd: np.ndarray | None = None
        self._hold_kp: np.ndarray | None = None
        self._hold_kd: np.ndarray | None = None
        self._transition_q_hold: np.ndarray | None = None
        self._transition_started_at: float | None = None
        self._gc_model = None
        self._gc_data = None

    @property
    def last_tau_g(self) -> np.ndarray:
        """最近一次发给 arm 组的重力前馈力矩 ``g(q)``，单位 N·m。"""
        return self._last_tau_g.copy()

    def start(self) -> None:
        """连接总线、切 MIT、使能，并启动控制循环。"""
        if self._running:
            raise RuntimeError("GravityCompensation 已在运行，请先调用 end()")

        robot = self.rebotarm
        if robot.control_loop_active:
            raise RuntimeError("A control loop is already active")
        self._resolve_params(robot.arm.num_joints)
        robot.connect()
        try:
            self._start_mit(robot)
        except BaseException:
            robot.disconnect()
            raise

    def _start_mit(self, robot):
        before = self._positions(initial=True, before_enable=True)
        self._gravity_comp_torque(before)
        if not robot.arm.mode_mit() or (robot.has_gripper and not robot.gripper.mode_mit()):
            raise RuntimeError("Failed to configure gravity compensation MIT mode")
        robot.disable_all()
        time.sleep(.1)
        if self._enabled_joints:
            for name in self._enabled_joints:
                robot.enable_joint(name)
        else:
            robot.arm.enable(strict=True)
            if robot.has_gripper:
                robot.gripper.enable(strict=True)
        q_hold = self._positions(initial=True)
        if not self._guard.edge_clear(before * self._joint_direction, q_hold * self._joint_direction):
            raise RuntimeError("Collision during gravity takeover")
        self._prime_gripper()
        # Begin at the already-active position-hold gains.  The control
        # loop follows measured position while smoothly reducing these
        # gains to the compliant gravity-compensation values.
        self._transition_q_hold = q_hold.copy()
        measured = q_hold * self._joint_direction
        self._start_blend = StopBlend(measured, np.clip(measured, self._guard.low, self._guard.high),
                                      MotionLimits().arrays())
        self._transition_started_at = None

        self._counter = 0
        robot.start_control_loop(self._loop_cb, rate=robot.rate)
        # Start the fade only after every motor has entered MIT and is
        # holding the measured pose.  Mode-switch latency must not consume
        # part of the configured transition interval.
        self._transition_started_at = time.perf_counter()
        self._running = True

    def end(self) -> None:
        """停止重力补偿并维持当前位置（与网页停止重补行为一致）。

        停止控制循环，用刚性增益 + 重力前馈保持当前位置。
        电机保持使能，不断开 CAN。如需安全归零并断开，
        请在调用 end() 后执行 safe_home() + rebotarm.disconnect()。
        """
        if not self._running:
            return
        robot = self.rebotarm
        robot.stop_control_loop()
        if robot.temperature_stop_reason:
            self._running = False
            return

        # Hold current position with stiff gains + gravity feedforward,
        # matching the web "stop gravity compensation" behaviour.
        self._running = False
        if getattr(robot, "control_loop_error", None) is not None:
            return
        try:
            q_hold = self._positions(initial=True)
            self._prime_gripper()
            self._send(q_hold, np.zeros(6), self._hold_kp, self._hold_kd, self._gravity_comp_torque(q_hold))
        except BaseException:
            if not robot.temperature_stop_reason:
                robot.disable_all()
            raise

    def __enter__(self) -> "GravityCompensation":
        return self

    def __exit__(self, *args) -> None:
        self.end()

    # ------------------------------------------------------------------
    # transition helpers (ported from hardware_manager.py)
    # ------------------------------------------------------------------

    def _resolve_params(self, n: int) -> None:
        """Resolve scalar-or-list params to per-joint arrays of length n."""
        self._tau_scale = self._resolve_vector(self._tau_scale_raw, n, "tau_scale")
        self._joint_direction = self._resolve_vector(
            self._joint_direction_raw, n, "joint_direction"
        )
        self._compliant_kp = np.full(n, float(self._kp))
        self._compliant_kd = np.full(n, float(self._kd))
        self._hold_kp = (
            self._resolve_vector(self._hold_kp_raw, n, "hold_kp")
            if self._hold_kp_raw is not None
            else getattr(
                self.rebotarm.arm, "_mit_kp", np.full(n, float(self._kp))
            ).copy()
        )
        self._hold_kd = (
            self._resolve_vector(self._hold_kd_raw, n, "hold_kd")
            if self._hold_kd_raw is not None
            else getattr(
                self.rebotarm.arm, "_mit_kd", np.full(n, float(self._kd))
            ).copy()
        )

        robot = self.rebotarm
        if (n != 6 or not np.all(np.abs(self._joint_direction) == 1.)
                or not np.isfinite(self._transition_duration) or self._transition_duration < 0.
                or not np.isfinite(self._tau_scale).all()):
            raise ValueError("Invalid gravity configuration")
        for gain in (self._hold_kp, self._hold_kd, self._compliant_kp, self._compliant_kd):
            if not np.isfinite(gain).all() or (gain < 0.).any():
                raise ValueError("Invalid MIT gain")
        if self._enabled_joints and (not set(self._enabled_joints).issubset(robot.joint_names)
                                     or len(set(self._enabled_joints)) != len(self._enabled_joints)):
            raise ValueError("Unknown or repeated enabled joint")
        self._use_gripper = robot.has_gripper and (not self._enabled_joints or "gripper" in self._enabled_joints)
        self._gc_model = load_robot_model(robot.urdf_path)
        self._gc_data = self._gc_model.createData()
        self._pad_q_for_model = pad_q_for_model
        self.dynamics = MotionDynamics(self._gc_model, *self._files, compensation=self._compensation)
        if list(self._gc_model.names)[1:7] != robot.arm.joint_names:
            raise ValueError("Gravity model joint order mismatch")
        tcp = robot.end_effector_frame or self._gc_model.frames[get_end_effector_frame_id(self._gc_model)].name
        validate_profile(robot.arm, tcp, self.dynamics.variant)
        self._low, self._high = feedback_bounds(self._gc_model, self.dynamics.variant)
        self._guard = CollisionChecker(robot.urdf_path)
        self._first = False
        self._previous_q = None

    @staticmethod
    def _resolve_vector(
        value: float | Sequence[float], n: int, label: str
    ) -> np.ndarray:
        if isinstance(value, (int, float)):
            return np.full(n, float(value))
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if len(arr) == 1:
            return np.full(n, float(arr[0]))
        if len(arr) != n:
            raise ValueError(f"{label} must be a scalar or {n} values")
        return arr

    def _positions(self, *, initial=False, before_enable=False):
        arm = self.rebotarm.arm
        if initial:
            q = arm.read_hold_positions(require_enabled=not before_enable, enabled_joints=self._enabled_joints or None)
        elif self._first:
            q = self._transition_q_hold.copy()
        else:
            q, velocity = arm.read_motion_feedback(max_age=FEEDBACK_TIMEOUT_S, enabled_joints=self._enabled_joints or None)
            if (np.shape(velocity) != (6,) or not np.isfinite(velocity).all()
                    or np.any(np.abs(velocity) > self._gc_model.velocityLimit[:6])):
                raise RuntimeError("Invalid gravity feedback velocity")
        if q is None or np.shape(q) != (6,) or not np.isfinite(q).all():
            raise RuntimeError("Missing or invalid gravity feedback")
        measured = q * self._joint_direction
        if (measured < self._low).any() or (measured > self._high).any() or self._guard.contact(measured):
            raise RuntimeError("Gravity feedback outside limits or in collision")
        if not initial and self._previous_q is not None:
            delta = measured - self._previous_q
            if np.linalg.norm(delta) > RESOLUTION and not self._guard.edge_clear(self._previous_q, measured):
                raise RuntimeError("Unsafe gravity feedback change")
        self._previous_q = measured.copy()
        return q

    def _prime_gripper(self):
        self._first = True
        if self._use_gripper:
            self._gripper_hold = self.rebotarm.gripper.read_hold_positions(require_enabled=True)

    def _send(self, q, velocity, kp, kd, tau):
        robot = self.rebotarm
        target = np.clip(q * self._joint_direction, self._guard.low, self._guard.high) * self._joint_direction
        limits = self.dynamics.limits
        if self._use_gripper and not self._first:
            self._gripper_hold = robot.gripper.read_motion_feedback(max_age=FEEDBACK_TIMEOUT_S)[0]
        if self._enabled_joints:
            # Continue sending frames for feedback from passive axes. Never
            # apply stiffness, damping or feedforward to those axes.
            active = np.array([name in self._enabled_joints for name in robot.arm.joint_names])
            kp, kd, tau = kp * active, kd * active, tau * active
        robot.arm.send_mit(target, vel=velocity, kp=kp, kd=kd, tau=np.clip(tau, -limits, limits), strict=True)
        if self._use_gripper:
            robot.gripper.send_mit(self._gripper_hold, strict=True)
        self._first = False

    def _gravity_comp_torque(self, q: np.ndarray) -> np.ndarray:
        """Scale gravity and offsets only. No friction or dynamic torque during teaching."""
        torque = self.dynamics.gravity(q * self._joint_direction)
        limits = self.dynamics.limits
        return np.clip(torque * self._joint_direction * self._tau_scale, -limits, limits)

    def _transition_blend(self, elapsed: float) -> float:
        """Smoothstep blend factor in [0, 1] over transition_duration."""
        ratio = float(
            np.clip(
                elapsed / max(self._transition_duration, 1e-6),
                0.0,
                1.0,
            )
        )
        # Smoothstep has zero slope at both ends, avoiding a gain derivative
        # step when entering the compliant mode.
        return ratio * ratio * (3.0 - 2.0 * ratio)

    # ------------------------------------------------------------------
    # safe shutdown — minimum-jerk home before disconnect
    # ------------------------------------------------------------------

    def safe_home(
        self,
        max_vel: float = 0.5,
        send_freq: float = 50.0,
        settle: float = 0.5,
        timeout: float = 15.0,
    ) -> None:
        """Minimum-jerk 归零轨迹 + 重力前馈。

        从当前位置平滑运动到零位，使用刚性增益保持稳定。
        应在 ``end()`` 之后、``disconnect()`` 之前调用。
        """
        if self.rebotarm.temperature_stop_reason:
            return
        if self._hold_kp is None:
            raise RuntimeError("safe_home() 需先调用 start()")
        robot = self.rebotarm
        if self._running or robot.control_loop_active:
            raise RuntimeError("Call end() before gravity homing")
        if getattr(robot, "control_loop_error", None) is not None:
            raise RuntimeError("Cannot home after a control fault")
        if (not np.isfinite([max_vel, send_freq, settle, timeout]).all() or
                min(max_vel, send_freq, timeout) <= 0 or settle < 0):
            raise ValueError("Invalid homing settings")
        try:
            self._park(max_vel, send_freq, settle, timeout)
        except BaseException:
            if not robot.temperature_stop_reason:
                robot.disable_all()
            raise

    def _park(self, max_vel, send_freq, settle, timeout):
        q = self._positions(initial=True)
        start = np.clip(q * self._joint_direction, self._guard.low, self._guard.high)
        if np.max(np.abs(q)) < .01:
            return
        home = parking_pose(self.dynamics.variant, .01)
        if self._enabled_joints:
            for i, name in enumerate(self.rebotarm.arm.joint_names):
                if name not in self._enabled_joints:
                    home[i] = start[i]
        speed = np.minimum(max_vel, self._gc_model.velocityLimit[:6])
        path = plan_joints(Reference.rest(start), [home], (self._guard.low, self._guard.high),
                           MotionLimits(velocity=tuple(speed)).arrays())
        path.check(self._guard)
        # Planning can take longer than the stream freshness window. Acquire
        # the current pose again before sending the first parking packet.
        self._prime_gripper()
        started = time.monotonic()
        stable = None
        period = 1. / send_freq
        previous = started
        phase = 0.
        while not self.rebotarm.temperature_stop_reason:
            now = time.monotonic()
            elapsed = now - started
            if elapsed >= timeout:
                raise TimeoutError("Gravity homing timeout")
            if now - previous > period + FEEDBACK_TIMEOUT_S:
                raise TimeoutError("Gravity homing cycle timeout")
            phase += min(now - previous, 1.2 * period)
            previous = now
            q = self._positions(initial=self._first)
            ref = path.sample(phase)
            error = np.max(np.abs(ref.q - q * self._joint_direction))
            self._send(ref.q * self._joint_direction, ref.v * self._joint_direction,
                       self._hold_kp, self._hold_kd, self._gravity_comp_torque(q))
            if phase >= path.duration and error < .005:
                if stable is None:
                    stable = now
                if now - stable >= settle:
                    return
            else:
                stable = None
            time.sleep(max(0., period - (time.monotonic() - now)))

    def _loop_cb(self, robot: RebotArm, dt: float) -> None:
        if not np.isfinite(dt) or not 0 < dt <= 1. / robot.rate + FEEDBACK_TIMEOUT_S:
            raise RuntimeError("Gravity servo cycle timeout")
        q = self._positions()
        self._last_tau_g = self._gravity_comp_torque(q)

        # Fade from stiff hold gains to compliant gains without a sudden
        # loss of stiffness at gravity-compensation startup.
        transition_started_at = self._transition_started_at
        elapsed = (
            0.
            if transition_started_at is None
            else max(0.0, time.perf_counter() - transition_started_at)
        )
        blend = self._transition_blend(elapsed)
        kp = self._hold_kp + blend * (self._compliant_kp - self._hold_kp)
        kp = self._start_blend.apply(kp, dt)
        kd = self._hold_kd + blend * (self._compliant_kd - self._hold_kd)
        q_hold = self._transition_q_hold
        q_target = (
            q.copy()
            if q_hold is None
            else q_hold + blend * (q - q_hold)
        )
        if blend >= 1.0:
            self._transition_q_hold = None

        self._send(q_target, np.zeros(6), kp, kd, self._last_tau_g)

        self._counter += 1
        if self._log_every > 0 and self._counter % self._log_every == 0:
            print(
                f"[{self._counter:4d}] "
                f"tau_g = " + "  ".join(f"{t:+.3f}" for t in self._last_tau_g) + "  N·m"
            )
