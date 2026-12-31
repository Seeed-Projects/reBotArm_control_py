"""reBotArm 分组控制系统 — JointGroup 架构。

配置驱动的硬件抽象层：
  - 所有参数均在 config/rebotarm.yaml 中定义（hardware_yaml 指定硬件配置文件）
  - 关节按 groups 分组，每组独立控制模式
  - 统一 loop 中按组顺序同步发送，防止总线争用

使用示例::

    # arm 组 POS_VEL，gripper 组 MIT（解耦混合控制）
    arm = RebotArm()
    arm.connect()
    arm.arm.enable()
    arm.gripper.enable()
    arm.arm.mode_pos_vel()
    arm.gripper.mode_mit()

    def loop(ref, dt):
        ref.arm.send_pos_vel(joint_pos)
        ref.gripper.send_mit(gripper_pos)

    arm.start_control_loop(loop)

    # 全部组 MIT（纯测试）
    arm.arm.mode_mit()
    arm.gripper.mode_mit()

    arm.disconnect()
"""
from __future__ import annotations

import math
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import yaml

from motorbridge import Controller, Mode, CallError

from .temperature import TemperatureLimits, TemperatureProtection
from .._resources import ASSETS

_CFG_DIR = ASSETS / "config"
_GLOBAL_CFG = _CFG_DIR / "rebotarm.yaml"

# The existing initial DM read and hand-guidance reader use a 100 ms deadline.
FEEDBACK_TIMEOUT_S = .1


def _resolve_hw_cfg_path(hw_yaml: str | None = None) -> Path:
    if hw_yaml is None:
        if not _GLOBAL_CFG.exists():
            raise FileNotFoundError(f"{_GLOBAL_CFG} not found")
        data = yaml.safe_load(_GLOBAL_CFG.read_text())
        hw_yaml = data.get("hardware_yaml") if data else None
        if not hw_yaml:
            raise ValueError("hardware_yaml not set in rebotarm.yaml")

    p = Path(hw_yaml)
    if p.is_absolute():
        return p
    path = _CFG_DIR / hw_yaml
    if path.exists():
        return path
    raise FileNotFoundError(f"hardware config not found: {path}")


# --------------------------------------------------------------------------
# 配置加载
# --------------------------------------------------------------------------

@dataclass
class JointCfg:
    name: str
    motor_id: int
    feedback_id: int
    model: str
    vendor: str = "damiao"
    kp: float = 0.0
    kd: float = 0.0
    vel_kp: float = 0.0
    vel_ki: float = 0.0
    pos_kp: float = 0.0
    pos_ki: float = 0.0
    vlim: float = 0.0


def load_cfg(hw_yaml: str | None = None) -> dict:
    hw_path = _resolve_hw_cfg_path(hw_yaml)

    with open(hw_path, "r") as f:
        data = yaml.safe_load(f)

    joints = []
    for j in data.get("joints", []):
        mc = j.get("MIT", {})
        pc = j.get("POS_VEL", {})
        joints.append(JointCfg(
            name=j["name"],
            motor_id=int(j["motor_id"]),
            feedback_id=int(j["feedback_id"]),
            model=str(j.get("model", "4340P")),
            vendor=str(j.get("vendor", "damiao")).lower(),
            kp=float(mc.get("kp", 0.0)),
            kd=float(mc.get("kd", 0.0)),
            vel_kp=float(pc.get("vel_kp", 0.0)),
            vel_ki=float(pc.get("vel_ki", 0.0)),
            pos_kp=float(pc.get("pos_kp", 0.0)),
            pos_ki=float(pc.get("pos_ki", 0.0)),
            vlim=float(pc.get("vlim", 2.0)),
        ))

    return {
        "name": data.get("name", "reBotArm"),
        "channel": data.get("channel", "/dev/ttyACM0"),
        "rate": float(data.get("rate", 500.0)),
        "groups": data.get("groups", {}),
        "joints": joints,
        "temperatures": TemperatureLimits(**data.get("temperatures", {})),
        "arm_control_mode": str(data.get("arm_control_mode", "posvel")),
        "urdf_path": data.get("urdf_path"),
        "end_effector_frame": data.get("end_effector_frame"),
    }


def load_gravity_compensation_config(
    profile: str,
    hw_yaml: str | None = None,
) -> dict:
    """Load one gravity-compensation profile from the active hardware YAML.

    Profile values override the legacy/default keys directly under
    ``gravity_compensation``. Hardware YAML files without ``profiles`` remain
    compatible and return their legacy/default gravity-compensation mapping.
    """
    hw_path = _resolve_hw_cfg_path(hw_yaml)
    with open(hw_path, "r") as f:
        data = yaml.safe_load(f) or {}

    gravity_cfg = data.get("gravity_compensation", {}) or {}
    if not isinstance(gravity_cfg, dict):
        raise TypeError("gravity_compensation must be a mapping")

    profiles = gravity_cfg.get("profiles", {}) or {}
    if not isinstance(profiles, dict):
        raise TypeError("gravity_compensation.profiles must be a mapping")

    if not profiles:
        return {
            key: value
            for key, value in gravity_cfg.items()
            if key != "profiles"
        }
    if profile not in profiles:
        available = ", ".join(sorted(str(name) for name in profiles))
        raise KeyError(
            f"Unknown gravity-compensation profile {profile!r}; "
            f"available: {available}"
        )

    profile_cfg = profiles[profile]
    if not isinstance(profile_cfg, dict):
        raise TypeError(
            f"gravity_compensation.profiles.{profile} must be a mapping"
        )

    merged = {
        key: value
        for key, value in gravity_cfg.items()
        if key != "profiles"
    }
    merged.update(profile_cfg)
    return merged


# --------------------------------------------------------------------------
# NoOpGroup — 无执行器时的空操作桩
# --------------------------------------------------------------------------

class NoOpGroup:
    """当配置中不存在 gripper 组时的空实现。

    所有属性和方法与 JointGroup 接口兼容，但不对电机发送任何指令，
    方便用户代码在有/无夹爪时共用同一套逻辑，无需条件判断。
    """

    name: str = "gripper"
    _mode: str = "mit"

    @property
    def num_joints(self) -> int:
        return 0

    @property
    def joint_names(self) -> List[str]:
        return []

    @property
    def mode(self) -> str:
        return "mit"

    def enable(self) -> None:
        pass

    def disable(self) -> None:
        pass

    def mode_mit(self, kp=None, kd=None) -> bool:
        self._mode = "mit"
        return True

    def mode_pos_vel(self, vlim=None) -> bool:
        self._mode = "pos_vel"
        return True

    def mode_vel(self) -> bool:
        self._mode = "vel"
        return True

    def send_mit(self, pos, vel=None, kp=None, kd=None, tau=None) -> None:
        pass

    def send_pos_vel(self, pos, vlim=None) -> None:
        pass

    def send_vel(self, vel) -> None:
        pass

    def get_positions(self) -> np.ndarray:
        return np.array([], dtype=np.float64)

    def get_velocities(self) -> np.ndarray:
        return np.array([], dtype=np.float64)

    def __repr__(self) -> str:
        return "NoOpGroup(gripper, no actuator)"


# --------------------------------------------------------------------------
# JointGroup — 单组关节控制
# --------------------------------------------------------------------------

class JointGroup:
    """一组关节的独立控制器。

    每组拥有独立的控制模式（MIT / POS_VEL）、PID 参数和电机列表，
    可单独使能、切换模式、发送命令。

    由 RebotArm 通过 __getattr__ 代理访问，例如 arm.arm / arm.gripper。
    组内关节数量、顺序由配置决定。
    """

    def __init__(
        self,
        name: str,
        joint_names: List[str],
        all_joints: List[JointCfg],
        motor_map: Dict[str, any],
        ctrl_map: Dict[str, Controller],
        protection: TemperatureProtection | None = None,
        writer_cancelled: Callable[[], bool] | None = None,
    ) -> None:
        self._protection = protection
        self._writer_cancelled = writer_cancelled
        self.name = name
        self._all_joints = all_joints
        self._jn: List[str] = joint_names
        self._jcfgs: List[JointCfg] = [
            next(j for j in all_joints if j.name == n) for n in joint_names
        ]
        self._mm: Dict[str, any] = motor_map
        self._cm: Dict[str, Controller] = ctrl_map
        self._mode: str = "mit"
        self._motion_frames: dict[str, tuple[int, float]] = {}
        self.motion_feedback_age = np.zeros(len(self._jcfgs))
        self.motion_feedback_velocity = self.motion_feedback_torque = None
        self._mit_kp: np.ndarray = np.array([j.kp for j in self._jcfgs], dtype=np.float64)
        self._mit_kd: np.ndarray = np.array([j.kd for j in self._jcfgs], dtype=np.float64)
        self._pv_vlim: np.ndarray = np.array([j.vlim for j in self._jcfgs], dtype=np.float64)

    # ── 属性 ────────────────────────────────────────────────────────────

    @property
    def num_joints(self) -> int:
        return len(self._jn)

    @property
    def joint_names(self) -> List[str]:
        return list(self._jn)

    @property
    def mode(self) -> str:
        return self._mode

    # ── 使能 / 失能 ────────────────────────────────────────────────────

    @contextmanager
    def _command(self):
        # A callback waiting on the thermal lock must not resume writing
        # after a stop. Independent commands in a new session are unaffected.
        with self._protection.command() if self._protection else nullcontext():
            if self._writer_cancelled is not None and self._writer_cancelled():
                raise RuntimeError("Stopped control loop")
            yield

    def _enable(self, names, enable):
        with self._command():
            if self._protection:
                self._protection.before_enable(names)
            enable()

    def enable(self, *, strict: bool = False) -> None:
        if strict:
            self._motion_frames.clear()
            self.motion_feedback_velocity = self.motion_feedback_torque = None
            for jc in self._jcfgs:
                self._enable([jc.name], self._mm[jc.name].enable)
            return
        by_vendor: Dict[str, List[str]] = {}
        for jc in self._jcfgs:
            by_vendor.setdefault(jc.vendor, []).append(jc.name)
        for vendor in by_vendor:
            try:
                self._enable([j.name for j in self._all_joints if j.vendor == vendor],
                             self._cm[vendor].enable_all)
            except CallError as e:
                print(f"[{self.name}/enable] {e}")
            time.sleep(0.05)

    def disable(self) -> None:
        by_vendor: Dict[str, List[str]] = {}
        for jc in self._jcfgs:
            by_vendor.setdefault(jc.vendor, []).append(jc.name)
        for vendor in by_vendor:
            try:
                protection = self._protection
                with protection.lock if protection else nullcontext():
                    if protection:
                        protection.abort_return()
                    self._cm[vendor].disable_all()
                    if protection:
                        protection.armed.difference_update(j.name for j in self._all_joints if j.vendor == vendor)
            except CallError as e:
                print(f"[{self.name}/disable] {e}")
            time.sleep(0.05)

    # ── 模式切换 ────────────────────────────────────────────────────────

    def _write_pv_params(self, jc: JointCfg) -> bool:
        m = self._mm[jc.name]
        try:
            if jc.vendor == "robstride":
                m.robstride_write_param_f32(0x7017, jc.vlim)
                time.sleep(0.01)
                m.robstride_write_param_f32(0x701F, jc.vel_kp)
                time.sleep(0.01)
                m.robstride_write_param_f32(0x7020, jc.vel_ki)
                time.sleep(0.01)
                m.robstride_write_param_f32(0x701E, jc.pos_kp)
            elif jc.vendor == "damiao":
                m.write_register_f32(25, jc.vel_kp)
                m.write_register_f32(26, jc.vel_ki)
                m.write_register_f32(27, jc.pos_kp)
                m.write_register_f32(28, jc.pos_ki)
            time.sleep(0.02)
        except Exception as e:
            print(f"[{self.name}/pv_params/{jc.name}] {e}")
            return False
        return True

    def mode_mit(
        self,
        kp: Optional[np.ndarray] = None,
        kd: Optional[np.ndarray] = None,
    ) -> bool:
        self._mode = "mit"
        if kp is not None:
            self._mit_kp = np.asarray(kp, dtype=np.float64).reshape(-1)
        if kd is not None:
            self._mit_kd = np.asarray(kd, dtype=np.float64).reshape(-1)
        ok = True
        for jc in self._jcfgs:
            try:
                with self._command():
                    self._mm[jc.name].ensure_mode(Mode.MIT, 1000)
            except CallError as e:
                print(f"[{self.name}/mode_mit/{jc.name}] {e}")
                ok = False
            time.sleep(0.05)
        time.sleep(0.2)
        return ok

    def mode_pos_vel(
        self,
        vlim: Optional[np.ndarray] = None,
    ) -> bool:
        self._mode = "pos_vel"
        if vlim is not None:
            self._pv_vlim = np.asarray(vlim, dtype=np.float64).reshape(-1)
        ok = True
        for jc in self._jcfgs:
            with self._command():
                if not self._write_pv_params(jc):
                    ok = False
            try:
                with self._command():
                    self._mm[jc.name].ensure_mode(Mode.POS_VEL, 1000)
            except CallError as e:
                print(f"[{self.name}/mode_pos_vel/{jc.name}] {e}")
                ok = False
            time.sleep(0.05)
        time.sleep(0.2)
        return ok

    def mode_vel(self) -> bool:
        self._mode = "vel"
        ok = True
        for jc in self._jcfgs:
            try:
                with self._command():
                    self._mm[jc.name].ensure_mode(Mode.VEL, 1000)
            except CallError as e:
                print(f"[{self.name}/mode_vel/{jc.name}] {e}")
                ok = False
            time.sleep(0.05)
        time.sleep(0.2)
        return ok

    # ── MIT 发送 ────────────────────────────────────────────────────────

    def send_mit(
        self,
        pos: np.ndarray,
        vel: Optional[np.ndarray] = None,
        kp: Optional[np.ndarray] = None,
        kd: Optional[np.ndarray] = None,
        tau: Optional[np.ndarray] = None,
        *, strict: bool = False,
    ) -> None:
        n = self.num_joints
        pos = np.asarray(pos, dtype=np.float64).reshape(-1)
        if vel is None:
            vel = np.zeros(n)
        if tau is None:
            tau = np.zeros(n)
        if kp is None:
            kp = self._mit_kp
        if kd is None:
            kd = self._mit_kd

        if strict and (any(np.shape(x) != (n,) or not np.isfinite(x).all()
                           for x in (pos, vel, kp, kd, tau))
                       or np.any(np.asarray(kp) < 0.) or np.any(np.asarray(kd) < 0.)):
            raise ValueError(f"{self.name}: invalid MIT packet")
        with self._command():
            for i, jc in enumerate(self._jcfgs):
                try:
                    self._mm[jc.name].send_mit(
                        float(pos[i]),
                        float(vel[i]),
                        float(kp[i]),
                        float(kd[i]),
                        float(tau[i]),
                    )
                except CallError:
                    if strict:
                        raise

    # ── POS_VEL 发送 ───────────────────────────────────────────────────

    def send_pos_vel(
        self,
        pos: np.ndarray,
        vlim: Optional[np.ndarray] = None,
        *, strict: bool = False,
    ) -> None:
        pos = np.asarray(pos, dtype=np.float64).reshape(-1)
        if vlim is None:
            vlim = self._pv_vlim
        if strict and (any(np.shape(x) != (self.num_joints,) or not np.isfinite(x).all()
                           for x in (pos, vlim)) or np.any(np.asarray(vlim) <= 0.)):
            raise ValueError(f"{self.name}: invalid POS_VEL packet")
        vlim = np.asarray(vlim, dtype=np.float64).reshape(-1)
        with self._command():
            for i in range(min(len(pos), len(vlim))):
                try:
                    self._mm[self._jcfgs[i].name].send_pos_vel(
                        float(pos[i]),
                        float(vlim[i]),
                    )
                except CallError:
                    if strict:
                        raise

    # ── VEL 发送 ───────────────────────────────────────────────────────

    def send_vel(self, vel: np.ndarray) -> None:
        vel = np.asarray(vel, dtype=np.float64).reshape(-1)
        with self._command():
            for i in range(min(len(vel), self.num_joints)):
                try:
                    self._mm[self._jcfgs[i].name].send_vel(float(vel[i]))
                except CallError:
                    pass

    # ── 状态读取 ───────────────────────────────────────────────────────

    def _poll_feedback(self) -> None:
        """仅处理 CAN 接收队列中的反馈帧（快速，无总线发送）。"""
        seen: set[str] = set()
        for jc in self._jcfgs:
            if jc.vendor not in seen:
                seen.add(jc.vendor)
                try:
                    self._cm[jc.vendor].poll_feedback_once()
                except Exception:
                    pass

    def _request_feedback(self) -> None:
        """发送显式反馈请求帧 + 处理接收队列（慢，有总线发送）。"""
        for jc in self._jcfgs:
            try:
                self._mm[jc.name].request_feedback()
            except Exception:
                pass
        self._poll_feedback()

    def get_positions(self, request_feedback: bool = True) -> np.ndarray:
        if request_feedback:
            self._request_feedback()

        out: list[float] = []
        for jc in self._jcfgs:
            m = self._mm[jc.name]
            st = m.get_state()
            if st is not None:
                out.append(st.pos)
            else:
                # 缓存为空时回退到 SDO 读取（安全兜底）
                if jc.vendor == "robstride":
                    try:
                        out.append(float(m.robstride_get_param_f32(0x7019)))
                        continue
                    except CallError:
                        pass
                out.append(0.0)
        return np.array(out, dtype=np.float64)

    def get_velocities(self, request_feedback: bool = True) -> np.ndarray:
        # NOTE (RobStride): the cached state has the same staleness problem as
        # get_positions, and the mechVel param (0x701A) was measured NOT to be
        # rad/s on RS firmware (inconsistent scale/sign vs dq/dt, 2026-07-17).
        # For a live velocity on RobStride, finite-difference get_positions().
        if request_feedback:
            self._request_feedback()
        return np.array([
            self._mm[jc.name].get_state().vel
            if self._mm[jc.name].get_state() is not None else 0.0
            for jc in self._jcfgs
        ], dtype=np.float64)

    def read_hold_positions(self, *, require_enabled=False, enabled_joints=None) -> np.ndarray:
        """Read a qualified initial posture. Disabled drives can be checked before enable.

        RobStride's register read supplies the unwrapped mechanical position.
        A separate status frame confirms drive identity, health and enable state.
        DM requires a new reply to the position request.
        """
        positions = []
        oldest = time.monotonic()
        for jc in self._jcfgs:
            motor = self._mm[jc.name]
            rs = jc.vendor == "robstride"
            expected = (enabled_joints is None or jc.name in enabled_joints) if require_enabled else None
            if rs:
                before = None
                if hasattr(motor, "robstride_get_param_f32_host_id"):
                    pos = motor.robstride_get_param_f32_host_id(0x7019, jc.feedback_id, 30)
                else:
                    pos = motor.robstride_get_param_f32(0x7019)
            else:
                before = motor.get_state_snapshot()
                motor.request_feedback()
            deadline = time.monotonic() + FEEDBACK_TIMEOUT_S
            while True:
                self._cm[jc.vendor].poll_feedback_once()
                sample = motor.get_state_snapshot()
                if sample is not None and (before is None or sample.feedback_sequence > before.feedback_sequence):
                    if not 0 <= sample.feedback_age_s <= FEEDBACK_TIMEOUT_S or sample.feedback_sequence < 0:
                        raise RuntimeError(f"{jc.name}: invalid startup feedback")
                    snap = sample.state
                    self._validate_motion_state(jc, snap, motor.get_state(), enabled=None)
                    if expected is None or (snap.status_code != 0) == expected:
                        if not rs:
                            pos = snap.pos
                        if not np.isfinite(pos):
                            raise RuntimeError(f"{jc.name}: invalid initial position")
                        oldest = min(oldest, time.monotonic() - sample.feedback_age_s)
                        positions.append(pos)
                        break
                    # A disabled reply may still be in flight after enabling.
                    # An unexpectedly enabled passive axis is always an error.
                    if not expected:
                        raise RuntimeError(f"{jc.name}: unexpectedly enabled joint")
                    if not rs:
                        before = sample
                        motor.request_feedback()
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"{jc.name}: missing startup position or enable acknowledgement")
                time.sleep(.001)
        if require_enabled and time.monotonic() - oldest > FEEDBACK_TIMEOUT_S:
            raise RuntimeError("Startup feedback expired during acquisition")
        return np.asarray(positions, dtype=np.float64)

    @staticmethod
    def _validate_motion_state(jc, snap, state, enabled):
        if snap is None or state is None:
            raise RuntimeError(f"{jc.name}: missing drive state")
        rs = jc.vendor == "robstride"
        ids = (((snap.arbitration_id >> 8) & 0xff, snap.arbitration_id & 0xff) if rs
               else (snap.can_id, snap.arbitration_id))
        if ids != (jc.motor_id, jc.feedback_id):
            raise RuntimeError(f"{jc.name}: feedback ID mismatch")
        running = 2 if rs else 1
        valid = (0, running) if enabled is None else (running if enabled else 0,)
        if (getattr(state, "fault_code", 0) or getattr(snap, "fault_code", 0)
                or snap.status_code not in valid or (rs and (snap.arbitration_id >> 16) & 0x3f)):
            raise RuntimeError(f"{jc.name}: drive fault or unexpected enable state")
        if not all(map(math.isfinite, (snap.pos, snap.vel, snap.torq, snap.t_mos, 0. if rs else snap.t_rotor))):
            raise RuntimeError(f"{jc.name}: non-finite feedback")

    def read_motion_feedback(self, max_age: float, *, enabled_joints=None) -> tuple[np.ndarray, np.ndarray]:
        """Read one coherent streamed sample per drive. Never substitute zero.

        A repeated sequence retains the timestamp of the original frame even
        if a bridge reports its age as zero again. No blocking register reads.
        """
        if not np.isfinite(max_age) or max_age <= 0.:
            raise ValueError("Expected a positive feedback age limit")
        for vendor in {jc.vendor for jc in self._jcfgs}:
            self._cm[vendor].poll_feedback_once()
        positions, velocities, torques, times = [], [], [], []
        for jc in self._jcfgs:
            motor = self._mm[jc.name]
            sample = motor.get_state_snapshot()
            state = motor.get_state()  # Snapshot may omit the decoded fault bits.
            now = time.monotonic()
            if (sample is None or sample.state is None or state is None
                    or not 0 <= sample.feedback_age_s <= max_age):
                raise RuntimeError(f"{jc.name}: missing or stale feedback")
            sequence = sample.feedback_sequence
            if not isinstance(sequence, (int, np.integer)) or sequence < 0:
                raise RuntimeError(f"{jc.name}: invalid feedback sequence")
            stamp = now - sample.feedback_age_s
            last = self._motion_frames.get(jc.name)
            if last is not None:
                if sequence < last[0]:
                    raise RuntimeError(f"{jc.name}: feedback sequence went backwards")
                if sequence == last[0]:
                    stamp = min(last[1], stamp)
                if now - stamp > max_age:
                    raise RuntimeError(f"{jc.name}: repeated stale feedback")
            times.append(stamp)
            snap = sample.state
            self._validate_motion_state(jc, snap, state, enabled_joints is None or jc.name in enabled_joints)
            self._motion_frames[jc.name] = sequence, stamp
            positions.append(snap.pos)
            velocities.append(snap.vel)
            torques.append(snap.torq)
        self.motion_feedback_age = time.monotonic() - np.asarray(times)
        if np.any(self.motion_feedback_age > max_age):
            raise RuntimeError("Feedback expired during acquisition")
        # Retain the same validated frames for optional telemetry. A logger
        # must not poll the bus again or race the control loop for feedback.
        self.motion_feedback_velocity = np.asarray(velocities)
        self.motion_feedback_torque = np.asarray(torques)
        return np.asarray(positions), self.motion_feedback_velocity

    def get_feedback_positions(self) -> np.ndarray | None:
        """Read group positions without synthesizing values for missing feedback."""
        self._request_feedback()
        positions = []
        for jc in self._jcfgs:
            try:
                state = self._mm[jc.name].get_state()
            except CallError:
                return None
            if state is None:
                return None
            positions.append(state.pos)
        return np.asarray(positions, dtype=np.float64)

    def __repr__(self) -> str:
        return f"JointGroup({self.name!r}, joints={self.num_joints}, mode={self._mode})"


# --------------------------------------------------------------------------
# RebotArm — 分组控制器容器
# --------------------------------------------------------------------------

class RebotArm:
    """reBotArm 分组控制系统。

    持有多个 JointGroup，每组独立控制模式，独立发送命令，
    在同一个控制循环中按组顺序同步发送，防止总线争用。

    按组访问（通过 __getattr__）::

        arm.arm       # 机械臂关节组
        arm.gripper   # 夹爪关节组（如果有）

    也可以通过 groups 字典::

        arm.groups["arm"]
        arm.groups["gripper"]

    手动添加组::

        arm.add_group("custom", ["joint1", "joint2"])
    """

    def __init__(self, hw_yaml: str | None = None, *, rate: float | None = None) -> None:
        """Read configuration only. An optional loop rate applies to this instance."""
        self._hw_yaml = _resolve_hw_cfg_path(hw_yaml).name
        cfg = load_cfg(hw_yaml)

        self._name: str = cfg["name"]
        self._channel: str = cfg["channel"]
        self._rate: float = cfg["rate"] if rate is None else float(rate)
        self._all_joints: List[JointCfg] = cfg["joints"]
        self._groups_def: dict = cfg["groups"]
        self._arm_control_mode: str = cfg.get("arm_control_mode", "posvel")
        self._urdf_path: str | None = cfg["urdf_path"]
        self._end_effector_frame: str | None = cfg["end_effector_frame"]

        self._ctrl_map: Dict[str, Controller] = {}
        self._motor_map: Dict[str, any] = {}
        self._groups: Dict[str, JointGroup] = {}

        self._running = False
        self._ctrl_thread: Optional[threading.Thread] = None
        self._ctrl_fn: Optional[Callable] = None
        self.control_loop_error: Exception | None = None
        self._ctrl_rate: float = self._rate
        self._connected: bool = False

        self._protection = None
        if any(j.vendor in ("damiao", "robstride") for j in self._all_joints):
            self._protection = TemperatureProtection(
                self._all_joints, self._motor_map, cfg["temperatures"], self._stop_for_temperature,
            )
        self._build_groups()

    def connect(self) -> None:
        """连接总线、注册电机。模式切换需在 connect 后调用。"""
        if self._connected:
            return
        try:
            self._setup_motors()
            for group in self._groups.values():
                if isinstance(group, JointGroup):
                    group._motion_frames.clear()
            if self._protection:
                self._protection.start()
            self._connected = True
        except BaseException:
            if self._protection:
                self._protection.close()
            for ctrl in self._ctrl_map.values():
                ctrl.close()
            self._ctrl_map.clear()
            self._motor_map.clear()
            raise

    def _stop_for_temperature(self):
        self._running = False

    @property
    def temperature_stop_reason(self) -> str | None:
        """Latched protection reason for this connection, or None."""
        return self._protection.reason if self._protection else None

    def _make_controller(self, vendor: str) -> Controller:
        if self._channel.startswith("/dev/tty"):
            return Controller.from_dm_serial(self._channel, 921600)
        return Controller(self._channel)

    def _setup_motors(self) -> None:
        for jc in self._all_joints:
            vendor = jc.vendor
            if vendor not in self._ctrl_map:
                self._ctrl_map[vendor] = self._make_controller(vendor)
            ctrl = self._ctrl_map[vendor]

            if vendor == "damiao":
                mot = ctrl.add_damiao_motor(jc.motor_id, jc.feedback_id, jc.model)
            elif vendor == "robstride":
                mot = ctrl.add_robstride_motor(jc.motor_id, jc.feedback_id, jc.model)
            elif vendor == "myactuator":
                mot = ctrl.add_myactuator_motor(jc.motor_id, jc.feedback_id, jc.model)
            elif vendor == "hightorque":
                mot = ctrl.add_hightorque_motor(jc.motor_id, jc.feedback_id, jc.model)
            else:
                raise ValueError(f"Unsupported vendor: {vendor}")

            self._motor_map[jc.name] = mot

    def _writer_cancelled(self):
        return not self._running and self._ctrl_thread is threading.current_thread()

    def _build_groups(self) -> None:
        for gname, gdef in self._groups_def.items():
            joints_def = gdef.get("joints", [])
            g = JointGroup(
                name=gname,
                joint_names=joints_def,
                all_joints=self._all_joints,
                motor_map=self._motor_map,
                ctrl_map=self._ctrl_map,
                protection=self._protection,
                writer_cancelled=self._writer_cancelled,
            )
            self._groups[gname] = g
        if "gripper" not in self._groups:
            self._groups["gripper"] = NoOpGroup()

    # ── 属性 ────────────────────────────────────────────────────────────

    @property
    def num_joints(self) -> int:
        return len(self._all_joints)

    @property
    def joint_names(self) -> List[str]:
        return [j.name for j in self._all_joints]

    @property
    def groups(self) -> Dict[str, JointGroup]:
        return self._groups

    @property
    def control_loop_active(self) -> bool:
        t = getattr(self, "_ctrl_thread", None)
        return t is not None and t.is_alive()

    @property
    def rate(self) -> float:
        return self._ctrl_rate

    @property
    def has_gripper(self) -> bool:
        return not isinstance(self._groups.get("gripper", None), NoOpGroup)

    @property
    def arm_control_mode(self) -> str:
        """从硬件配置文件读取的默认 arm 控制模式（"mit" 或 "posvel"）。"""
        return self._arm_control_mode

    @property
    def urdf_path(self) -> str | None:
        return self._urdf_path

    @property
    def end_effector_frame(self) -> str | None:
        return self._end_effector_frame

    @property
    def hardware_yaml(self) -> str:
        return self._hw_yaml

    def __getattr__(self, name: str) -> any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self._groups:
            return self._groups[name]
        raise AttributeError(name)

    # ── 手动添加组 ────────────────────────────────────────────────────

    def add_group(self, name: str, joint_names: List[str]) -> JointGroup:
        if name in self._groups:
            raise ValueError(f"组 {name!r} 已存在")
        g = JointGroup(
            name=name,
            joint_names=joint_names,
            all_joints=self._all_joints,
            motor_map=self._motor_map,
            ctrl_map=self._ctrl_map,
            protection=self._protection,
            writer_cancelled=self._writer_cancelled,
        )
        self._groups[name] = g
        return g

    # ── 全局使能 / 失能 ────────────────────────────────────────────────

    def enable_joint(self, name: str) -> None:
        motor = self._motor_map[name]
        with self._protection.command() if self._protection else nullcontext():
            if self._writer_cancelled():
                raise RuntimeError("Stopped control loop")
            if self._protection:
                self._protection.before_enable([name])
            motor.enable()

    def enable_all(self) -> None:
        for g in self._groups.values():
            g.enable()

    def disable_all(self) -> None:
        for g in self._groups.values():
            g.disable()

    # ── 零点 ────────────────────────────────────────────────────────────

    def set_zero(self, poll_max: int = 200, poll_interval: float = 0.05) -> None:
        self.disable_all()
        time.sleep(0.3)
        for jc in self._all_joints:
            for _ in range(poll_max):
                for m in self._motor_map.values():
                    try:
                        m.request_feedback()
                    except Exception:
                        pass
                for ctrl in self._ctrl_map.values():
                    try:
                        ctrl.poll_feedback_once()
                    except Exception:
                        pass
                st = self._motor_map[jc.name].get_state()
                if st is not None and st.status_code == 0:
                    break
                time.sleep(poll_interval)
            try:
                with self._protection.command() if self._protection else nullcontext():
                    self._motor_map[jc.name].set_zero_position()
            except CallError as e:
                print(f"[set_zero] {jc.name}: {e}")
            time.sleep(0.1)

    # ── 全局状态读取 ───────────────────────────────────────────────────

    def get_state(
        self,
        request_feedback: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if request_feedback:
            for m in self._motor_map.values():
                try:
                    m.request_feedback()
                except Exception:
                    pass
        for ctrl in self._ctrl_map.values():
            try:
                ctrl.poll_feedback_once()
            except Exception:
                pass
        pos, vel, torq = [], [], []
        for jc in self._all_joints:
            st = self._motor_map[jc.name].get_state()
            if st is not None:
                pos.append(st.pos)
                vel.append(st.vel)
                torq.append(st.torq)
            else:
                pos.append(0.0)
                vel.append(0.0)
                torq.append(0.0)
        return (
            np.array(pos, dtype=np.float64),
            np.array(vel, dtype=np.float64),
            np.array(torq, dtype=np.float64),
        )

    def get_positions(self) -> np.ndarray:
        return self.get_state()[0]

    def get_velocities(self) -> np.ndarray:
        return self.get_state()[1]

    def get_torques(self) -> np.ndarray:
        return self.get_state()[2]

    # ── 生命周期 ────────────────────────────────────────────────────────

    def disconnect(self) -> None:
        if not self._connected:
            return
        self.stop_control_loop()
        if self._protection:
            self._protection.close()
        self.disable_all()
        time.sleep(0.5)
        for ctrl in self._ctrl_map.values():
            ctrl.shutdown()
            time.sleep(0.1)
            ctrl.close()
        self._ctrl_map.clear()
        self._motor_map.clear()
        self._connected = False

    def estop(self) -> None:
        # Stop scheduling commands before asking the drives to disarm.
        # Do not wait for the servo thread before issuing the stop.
        self._running = False
        try:
            self.disable_all()
        finally:
            self.stop_control_loop()

    def reconnect(
        self,
        init_delay: float = 1.0,
        post_setup_delay: float = 0.5,
    ) -> None:
        self.disconnect()
        time.sleep(init_delay)
        self.connect()
        time.sleep(post_setup_delay)
        print("[reconnect] 控制器和电机已重新初始化")

    # ── 控制循环 ────────────────────────────────────────────────────────

    def start_control_loop(
        self,
        control_fn: Callable[["RebotArm", float], None],
        rate: Optional[float] = None,
    ) -> None:
        with self._protection.command() if self._protection else nullcontext():
            if self.control_loop_active:
                raise RuntimeError("控制循环已在运行，请先调用 stop_control_loop()")
            self._ctrl_rate = rate if rate is not None else self._rate
            if not np.isfinite(self._ctrl_rate) or self._ctrl_rate <= 0:
                raise ValueError("Control rate must be finite and positive")
            self.control_loop_error = None
            self._running = True
            self._ctrl_fn = control_fn
            self._ctrl_thread = threading.Thread(
                target=self._control_loop_impl,
                name="rebotarm-control-loop",
                daemon=True,
            )
            self._ctrl_thread.start()

    def _control_loop_impl(self) -> None:
        """Use monotonic deadlines. Skip missed slots instead of sending bursts."""
        period = 1. / self._ctrl_rate
        deadline = time.perf_counter()
        last = deadline - period
        while self._running:
            now = time.perf_counter()
            try:
                self._ctrl_fn(self, now - last)
            except Exception as exc:
                if self._running and not self.temperature_stop_reason:
                    self.control_loop_error = exc
                    self._running = False
                    self.disable_all()
                    raise
                break
            last = now
            deadline += period
            now = time.perf_counter()
            if deadline <= now:
                deadline += (int((now - deadline) / period) + 1) * period
            if self._running:
                time.sleep(max(0., deadline - time.perf_counter()))

    def stop_control_loop(self) -> None:
        self._running = False
        t = getattr(self, "_ctrl_thread", None)
        if t is not None and t is not threading.current_thread() and t.is_alive():
            t.join(timeout=5.0)

    # ── 上下文管理器 ───────────────────────────────────────────────────────

    def __enter__(self) -> "RebotArm":
        return self

    def __exit__(self, *args) -> None:
        self.disconnect()

    def __repr__(self) -> str:
        gs = ", ".join(f"{k}({g.num_joints}j)" for k, g in self._groups.items())
        return f"RebotArm({self._name!r}, [{gs}], rate={self._ctrl_rate}Hz)"
