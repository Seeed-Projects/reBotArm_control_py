"""In-memory transport and torque-limited six-axis MuJoCo drive model.

Units are rad, s, kg and N m. All delays, noise and drive parameters here
are explicit simulation assumptions. No MotorBridge controller is created.
"""
from collections import deque
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from ..actuator.rebotarm import FEEDBACK_TIMEOUT_S
from ..actuator import load_cfg
from ..kinematics import load_robot_model
from .model import make_plant


@dataclass(frozen=True)
class SimulationOptions:
    payload_kg: float = 0.
    delay_steps: int = 2
    encoder_std: float = 2e-5
    drive_time_s: float = .0015
    seed: int = 601
    drive_encoder_std: float = 0.
    drive_velocity_std: float = 0.
    initial_hold_ratio: float = 1.
    rate_hz: float | None = None
    position_step: float = 0.
    velocity_step: float = 0.
    mit_command_step: float = 0.
    encoder_bias_rad: tuple[float, ...] = (0.,) * 6

    def __post_init__(self):
        if np.shape(self.encoder_bias_rad) != (6,) or not np.isfinite(self.encoder_bias_rad).all():
            raise ValueError("Expected six finite encoder offsets in radians")
        object.__setattr__(self, "encoder_bias_rad", tuple(map(float, self.encoder_bias_rad)))
        values = [self.payload_kg, self.encoder_std, self.drive_time_s,
                  self.drive_encoder_std, self.drive_velocity_std, self.position_step,
                  self.velocity_step, self.mit_command_step]
        if not np.isfinite(values).all() or min(values) < 0 or self.drive_time_s <= 0:
            raise ValueError("Invalid payload, encoder noise or drive time")
        if type(self.delay_steps) is not int or self.delay_steps < 0:
            raise ValueError("Invalid feedback delay")
        if not 0 <= self.initial_hold_ratio <= 1:
            raise ValueError("Invalid initial holding torque fraction")
        if self.rate_hz is not None and (not np.isfinite(self.rate_hz) or self.rate_hz <= 0.):
            raise ValueError("Simulation frequency must be positive and finite")


class SimulatedGroup:
    """The same packet boundary used by RebotArmEndPose and JointGroup."""
    def __init__(self, robot, joints):
        self.robot = robot
        self.num_joints = len(joints)
        self._jcfgs = list(joints)
        self.joint_names = [j.name for j in joints]
        self._mit_kp = np.array([j.kp for j in joints])
        self._mit_kd = np.array([j.kd for j in joints])
        self._pv_vlim = np.array([j.vlim for j in joints])
        self.enabled = False
        self.mode = None

    def mode_mit(self, kp=None, kd=None):
        self.mode = "mit"
        return True

    def mode_pos_vel(self):
        self.mode = "posvel"
        return True

    def enable(self, *, strict=False):
        self.enabled = True

    def disable(self):
        self.enabled = False

    def get_feedback_positions(self):
        return self.robot.feedback[0].copy()

    def read_hold_positions(self, *, require_enabled=False, enabled_joints=None):
        if require_enabled and (not self.enabled or self.robot.lost or self.robot.feedback_age > FEEDBACK_TIMEOUT_S):
            raise RuntimeError("Offline enable acknowledgement or feedback missing")
        return self.get_feedback_positions()

    def get_positions(self, request_feedback=True):
        return self.get_feedback_positions()

    @property
    def motion_feedback_age(self):
        return self.robot.feedback_age

    def read_motion_feedback(self, max_age, *, enabled_joints=None):
        if self.robot.feedback_age > max_age or not np.isfinite(self.robot.feedback_age):
            raise RuntimeError("stale feedback")
        if self.robot.lost:
            raise RuntimeError("missing feedback")
        return tuple(x.copy() for x in self.robot.feedback)

    def _packet(self, mode, q):
        if not self.enabled or self.mode != mode:
            raise RuntimeError("Invalid offline drive state")
        if self.robot.fail_write:
            raise RuntimeError("simulated send failure")
        self.robot.reference = np.asarray(q, dtype=float).copy()
        self.robot.writes += 1

    def send_mit(self, pos, vel=None, kp=None, kd=None, tau=None, **kwargs):
        self._packet("mit", pos)
        self.robot.ref_v = np.zeros(6) if vel is None else np.array(vel)
        self.robot.ff = np.zeros(6) if tau is None else np.array(tau)
        self.robot.kp = self._mit_kp if kp is None else np.array(kp)
        self.robot.kd = self._mit_kd if kd is None else np.array(kd)

    def send_pos_vel(self, pos, vlim=None, **kwargs):
        self._packet("posvel", pos)
        self.robot.vlim = self._pv_vlim if vlim is None else np.array(vlim)


class SimulatedArm:
    """Manual clock. One tick executes the SDK's registered callback then advances physics."""
    has_gripper = False
    temperature_stop_reason = None

    def __init__(self, variant, start, *, options=SimulationOptions(), dynamics=None, friction=None, hw_yaml=None):
        self.variant = variant.lower()
        if self.variant not in ("rs", "dm"):
            raise ValueError("Expected 'rs' or 'dm'")
        cfg = load_cfg(hw_yaml or f"rebotarm_{self.variant}.yaml")
        if cfg["end_effector_frame"] != {"rs": "gripper_end", "dm": "end_link"}[self.variant]:
            raise ValueError("Simulated arm and hardware configuration must match")
        self.urdf_path = cfg["urdf_path"]
        self.end_effector_frame = cfg["end_effector_frame"]
        self.arm_control_mode = cfg["arm_control_mode"]
        self.rate = options.rate_hz if options.rate_hz is not None else cfg["rate"]
        self.dt = 1. / self.rate
        self.arm = SimulatedGroup(self, cfg["joints"][:6])
        self.groups = {"arm": self.arm}
        self.num_joints = 6
        self.model = load_robot_model(self.urdf_path)
        self.effort = self.model.effortLimit[:6].copy()
        self.options = options
        self.plant = make_plant(self.urdf_path, dynamics=dynamics, payload_kg=options.payload_kg)
        self.data = mj.MjData(self.plant)
        self._substeps = max(1, int(np.ceil(self.dt / .0005)))
        self.plant.opt.timestep = self.dt / self._substeps
        # Reflected rotor inertia and drive response are separate from rigid links.
        self.plant.dof_armature[:] = [.009, .012, .009, .003, .003, .0025]
        self.plant.dof_damping[:] = 0.
        self.plant.dof_frictionloss[:] = 0.
        mj.mj_setConst(self.plant, self.data)
        if np.shape(start) != (6,) or not np.isfinite(start).all():
            raise ValueError("Expected six finite initial angles")
        self.data.qpos[:] = start
        mj.mj_forward(self.plant, self.data)
        self.reference = np.array(start, dtype=float)
        self.decoded_reference = self.reference.copy()
        self.ref_v = np.zeros(6)
        self.ff = np.zeros(6)
        self.applied = np.clip(self.data.qfrc_bias * options.initial_hold_ratio, -self.effort, self.effort)
        self._pv_integral = self.applied.copy()
        self._response = -np.expm1(-self.plant.opt.timestep / options.drive_time_s)
        # The defaults are synthetic loads, never used as SDK feedforward.
        if friction is None:
            self.fv = np.array([.07, .1, .1, .025, .02, .02])
            self.fc = np.array([.20, .30, .30, .15, .12, .16] if self.variant == "rs" else
                               [1.4, .85, 1.2, .24, .15, .12])
        else:
            self.fv, self.fc = (np.array(x) for x in friction)
            if (self.fv.shape != (6,) or self.fc.shape != (6,) or not np.isfinite([self.fv, self.fc]).all()
                    or (self.fv < 0).any() or (self.fc < 0).any()):
                raise ValueError("Expected six finite, nonnegative friction coefficients per term")
        self._random = np.random.default_rng(options.seed)
        self._drive_random = np.random.default_rng(options.seed + 1)
        # A zero error moves both the reported angle and the drive's local
        # position sensor, not the physical link or its mechanical stop.
        self._bias = np.asarray(options.encoder_bias_rad)
        self.feedback = (self.reference + self._bias, np.zeros(6))
        self._delay = deque([self.feedback] * (options.delay_steps + 1), maxlen=options.delay_steps + 1)
        self.feedback_age = self.dt * options.delay_steps
        self.callback = None
        self.control_loop_active = self.connected = False
        self.fail_write = self.lost = False
        self.writes = 0
        self.clipped = False

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.stop_control_loop()
        self.disable_all()
        self.connected = False

    def disable_all(self):
        self.arm.disable()

    def get_state(self, request_feedback=True):
        return (*[x.copy() for x in self.feedback], self.applied.copy())

    def start_control_loop(self, callback, rate=None):
        if self.control_loop_active or (rate is not None and rate != self.rate):
            raise RuntimeError("Unexpected offline loop rate or second writer")
        self.callback = callback
        self.control_loop_active = True

    def stop_control_loop(self):
        self.control_loop_active = False

    def step(self):
        if not self.control_loop_active:
            raise RuntimeError("Offline control loop is stopped")
        self.callback(self, self.dt)
        if self.arm.enabled:
            self.advance()

    def advance(self):
        """Apply the last packet. POS_VEL uses a local PI velocity servo, no external torque."""
        m, d = self.plant, self.data
        h = m.opt.timestep
        self.clipped = False
        noise = None
        if self.options.drive_encoder_std or self.options.drive_velocity_std:
            noise = self._drive_random.normal(size=(self._substeps, 2, 6))
        quantum = self.options.mit_command_step if self.arm.mode == "mit" else 0.
        self.decoded_reference = (np.rint(self.reference / quantum) * quantum
                                  if quantum else self.reference)
        for i in range(self._substeps):
            error = self.decoded_reference - d.qpos - self._bias
            velocity = d.qvel
            if noise is not None:
                error -= noise[i, 0] * self.options.drive_encoder_std
                velocity = velocity + noise[i, 1] * self.options.drive_velocity_std
            if self.arm.mode == "mit":
                command = self.kp * error + self.kd * (self.ref_v - velocity) + self.ff
            else:
                # Closed firmware is not available. These are effective simulation gains.
                desired = np.clip(self._position_gain * error, -self.vlim, self.vlim)
                dv = desired - velocity
                self._pv_integral = np.clip(self._pv_integral + h * self._integral_gain * dv,
                                            -self.effort, self.effort)
                command = self._velocity_gain * dv + self._pv_integral
            self.clipped |= bool(np.any(np.abs(command) > self.effort))
            self.applied += self._response * (np.clip(command, -self.effort, self.effort) - self.applied)
            d.qfrc_applied[:] = self.applied - self.fv * d.qvel - self.fc * np.tanh(d.qvel / .05)
            mj.mj_step(m, d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise RuntimeError("Non-finite MuJoCo state")
        self._delay.append((d.qpos + self._bias, d.qvel.copy()))
        q, v = self._delay[0]
        q = q + self._random.normal(0, self.options.encoder_std, 6)
        v = v + self._random.normal(0, 20 * self.options.encoder_std, 6)
        if self.options.position_step:
            q = (np.floor(q / self.options.position_step) + .5) * self.options.position_step
        if self.options.velocity_step:
            v = np.rint(v / self.options.velocity_step) * self.options.velocity_step
        self.feedback = q, v

    _position_gain = np.array([45., 45., 45., 38., 38., 38.])
    _velocity_gain = np.array([6., 10., 8., 1.5, 1.3, 1.])
    _integral_gain = np.array([32., 45., 38., 9., 9., 8.])
