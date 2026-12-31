"""Six-axis end-pose motion, with planning on the caller and a single servo writer.

The legacy move methods remain asynchronous. True means the plan was
accepted. Use wait_until_idle() to wait for measured settling.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pinocchio as pin

from .cartesian_damping import compute_cartesian_damping_torque
from .hold_trim import HoldTrim
from .b601 import StopBlend, feedback_bounds, parking_pose, validate_profile
from ..actuator.rebotarm import FEEDBACK_TIMEOUT_S
from ..actuator import RebotArm
from ..dynamics import Compensation, MotionDynamics
from ..kinematics import (
    get_arm_joint_count, get_end_effector_frame_id, load_robot_model, pad_q_for_model, pos_rot_to_se3,
)
from ..trajectory import MotionLimits, TrajPlanParams, TrajProfile, track_trajectory
from ..trajectory.collision import CollisionChecker, RESOLUTION
from ..trajectory.planning import MotionPlanner
from ..trajectory.stream import ReferenceStream, in_home_window

# Scheduling hints only. Missing a join causes replanning, never a skipped
# collision check or a discontinuous splice. None joins at a stationary end.
_JOIN_HORIZONS_S = (.12, .25, None)
_SERVO_WAKE_MARGIN_S = .00062


class RebotArmEndPose:
    """Use the configured RS MIT or DM POS_VEL mode unless explicitly overridden."""

    _feedback_hold = False

    def __init__(
        self,
        rebotarm: RebotArm,
        dt: float = 0.01,
        profile: TrajProfile = TrajProfile.MIN_JERK,
        arm_control_mode: str | None = None,
        use_gravity_ff: bool = True,
        *,
        cartesian_damping: Sequence[float] | None = None,
        cartesian_damping_torque_limit: float | None = None,
        identified_urdf: str | Path | None = None,
        identified_npz: str | Path | None = None,
        mit_profile: str | Path | None = None,
        compensation: Compensation | None = None,
        limits: MotionLimits | None = None,
        posvel_lead_s: float = 0.,
    ) -> None:
        """dt is the Cartesian sampling interval. The hardware YAML sets the servo rate.

        An identification is opt-in and must match the hardware profile.
        mit_profile selects the paired calibration YAML from 14_mit_autotune.
        POS_VEL has no torque field. To use feedforward on DM select MIT
        explicitly. Cartesian damping uses base-aligned translation then
        rotation gains in N s/m and N m s/rad and a per-joint torque cap.
        """
        self.rebotarm = rebotarm
        self._arm_control_mode = rebotarm.arm_control_mode if arm_control_mode is None else arm_control_mode
        if self._arm_control_mode not in ("mit", "posvel"):
            raise ValueError("arm_control_mode must be 'mit' or 'posvel'")
        if (not np.isfinite(posvel_lead_s) or posvel_lead_s < 0.
                or (posvel_lead_s and self._arm_control_mode != "posvel")):
            raise ValueError("posvel_lead_s requires POS_VEL and a nonnegative measured lag")
        self._posvel_lead_s = float(posvel_lead_s)
        if not np.isfinite(dt) or dt <= 0 or not isinstance(profile, TrajProfile):
            raise ValueError("Expected a positive dt and a TrajProfile")
        if not np.isfinite(rebotarm.rate) or rebotarm.rate <= 0.:
            raise ValueError("Invalid control frequency")
        self._arm_group = rebotarm.groups.get("arm")
        self._gripper_group = rebotarm.groups.get("gripper")
        self._has_gripper = rebotarm.has_gripper
        if self._arm_group is None:
            raise ValueError("配置中缺少 arm 组，请检查 groups 配置")
        self._n = self._arm_group.num_joints
        self._model = load_robot_model(rebotarm.urdf_path)
        self._end_frame_id = (get_end_effector_frame_id(self._model) if rebotarm.end_effector_frame is None
                              else self._model.getFrameId(rebotarm.end_effector_frame))
        if (get_arm_joint_count(self._model, self._end_frame_id) != self._n or self._n != 6
                or list(self._model.names)[1:7] != self._arm_group.joint_names):
            raise ValueError("Arm group, TCP and six-axis URDF joint order must agree")
        self._control_data = self._model.createData()
        self._dt = dt
        self._period = 1. / rebotarm.rate
        self._traj_params = TrajPlanParams(dt=dt, profile=profile)
        self._use_gravity_ff = use_gravity_ff
        self._cartesian_damping = None
        self._damping_sample = None
        if cartesian_damping is not None:
            gains = np.asarray(cartesian_damping, dtype=float)
            if gains.shape != (6,) or not np.isfinite(gains).all() or np.any(gains < 0):
                raise ValueError("cartesian_damping requires six finite, nonnegative gains")
            if np.any(gains):
                if self._arm_control_mode != "mit":
                    raise ValueError("cartesian_damping requires MIT mode")
                if (cartesian_damping_torque_limit is None or not np.isfinite(cartesian_damping_torque_limit)
                        or cartesian_damping_torque_limit <= 0):
                    raise ValueError("cartesian_damping requires a positive, finite torque limit")
                self._cartesian_damping = gains.copy()
                self._cartesian_damping_torque_limit = float(cartesian_damping_torque_limit)
        if self._arm_control_mode != "mit" and any(x is not None for x in (
                identified_urdf, identified_npz, mit_profile, compensation)):
            raise ValueError("POS_VEL has no torque feedforward. Select arm_control_mode='mit' explicitly")
        self.dynamics = MotionDynamics(self._model, identified_urdf, identified_npz,
                                       compensation=compensation or Compensation())
        validate_profile(self._arm_group, self._model.frames[self._end_frame_id].name, self.dynamics.variant)
        self._drive = self.mit_profile_sha256 = None
        if mit_profile is not None:
            from ..calibration.drive import TunedDrive
            from ..calibration.profile import MITProfile
            if identified_npz is not None or not use_gravity_ff or compensation is not None:
                raise ValueError("MIT profile requires its identified URDF and default compensation")
            tuned, self.mit_profile_sha256 = MITProfile.read(
                mit_profile, self.dynamics, self._arm_group, self.rebotarm.rate)
            self._drive = TunedDrive(self.dynamics, tuned)
        speed, accel, jerk = (limits or MotionLimits()).arrays()
        speed = np.minimum(speed, self._model.velocityLimit[:6])
        if self._arm_control_mode == "posvel":
            speed = np.minimum(speed, self._arm_group._pv_vlim)
        if not np.isfinite(speed).all() or np.any(speed <= 0):
            raise ValueError("Invalid joint velocity limits")
        self._limits = (speed, accel, jerk)
        self._low = self._model.lowerPositionLimit[:6].copy()
        self._high = self._model.upperPositionLimit[:6].copy()
        # Feedback tolerance never widens the commanded joint range.
        self._feedback_low, self._feedback_high = feedback_bounds(self._model, self.dynamics.variant)
        self._changed = threading.Condition()
        self._planning = threading.Lock()
        self._lifecycle = threading.Lock()
        self._planner = self._guard = None
        self._running = self._closing = False
        self._loop_started = False
        self._servo_thread = None
        self._servo_free = threading.Event()
        self._servo_free.set()
        self._tick_stamp = 0.
        self._fault = self.last_error = None
        self._gripper_target = None
        self._reset(np.zeros(6))

    def _arrival_joint_tolerance(self):
        """Measured completion only. This does not affect commanded set points."""
        return .0015

    def _reset(self, q):
        self._draining = False
        self._home_threshold = self._arrival_joint_tolerance()
        self._home_tolerance = None
        if self._drive is not None:
            self._drive.reset()
        self._stream = ReferenceStream(q, self._period, self._limits)
        self._rest = True
        self._trim = HoldTrim(self.dynamics.settings, self.dynamics.limits,
                              self._arm_control_mode == "mit" and self._use_gravity_ff, self.dynamics.variant,
                              feedback_hold=self._feedback_hold)
        self._mit_feedforward = self._mit_command = None
        self._cancelled = False
        self._q_target = q.copy()
        self._qd_target = np.zeros(6)
        self._qdd_target = np.zeros(6)
        self._packet_speed = self._limits[0]
        self._path_peak_speed = 0.
        self._last_q = self._last_checked = q.copy()
        self._last_gripper = None
        self._previous_age = None
        self._feedback_shift = np.zeros(6)
        self._filtered_v = np.zeros(6)
        self._arrival_v = self._filtered_v
        self._gravity_q = q.copy()
        self._damping_sample = None
        self._takeover = True
        self._moving = False
        self._goal_pose = None

    def _yield_to_servo(self):
        """Bound planning chunks without changing Python's global switch interval.

        The main thread can repeatedly reacquire the GIL during short native
        calls. Let a concurrent writer finish its tick and wake up on time.
        A manually stepped simulator has no competing thread.
        """
        if self._servo_thread is None or self._servo_thread == threading.get_ident():
            return
        if self._fault or self.rebotarm.temperature_stop_reason:
            raise ValueError(self._fault or self.rebotarm.temperature_stop_reason)
        period = self._period
        if not self._servo_free.is_set():
            self._servo_free.wait(period)
        age = time.perf_counter() - self._tick_stamp
        # Reserve the tail of a cycle for wake-up. Slow control rates should
        # still leave the planner most of the time between two packets.
        if age >= max(.55 * period, period - _SERVO_WAKE_MARGIN_S):
            time.sleep(min(.0014, max(.00025, 1.15 * period - age)))
            if not self._servo_free.is_set():
                self._servo_free.wait(period)

    def _prepare_geometry(self):
        if self._planner is None:
            path = self.rebotarm.urdf_path
            checker = CollisionChecker(path, checkpoint=self._yield_to_servo)
            self._guard = CollisionChecker(path)
            self._planner = MotionPlanner(self._model, self._end_frame_id, checker,
                                          self._limits, self._traj_params)

    @staticmethod
    def _finite_measurement(q):
        q = np.asarray(q, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise RuntimeError("Invalid feedback: expected six finite joint angles")
        return q

    def _checked_measurement(self, q):
        q = self._finite_measurement(q)
        outside = np.flatnonzero((q < self._feedback_low) | (q > self._feedback_high))
        if outside.size:
            values = ", ".join(f"J{i+1}={q[i]:.5f} rad" for i in outside)
            raise RuntimeError(f"Invalid feedback or joint outside feedback limits: {values}")
        return q

    def _takeover_measurement(self, q):
        return self._checked_measurement(q)

    def _reset_for_takeover(self, measured, target):
        self._reset(target)
        self._start_blend = StopBlend(measured, target, self._limits)
        self._last_checked = self._last_q = self._gravity_q = measured.copy()

    def _initial_reference(self, measured):
        """Check the measured geometry before projecting to command bounds."""
        pair = self._guard.contact(measured)
        if pair:
            raise RuntimeError(f"Measured arm in collision before takeover: {pair[0]} / {pair[1]}")
        target = np.clip(measured, self._low, self._high)
        self._guard.validate(target)
        return target

    def start(self) -> None:
        with self._lifecycle:
            self._start()

    def _start(self):
        if self._running or self.rebotarm.control_loop_active:
            raise RuntimeError("控制循环已在运行")
        # No model parsing, mesh loading or file I/O while motors are enabled.
        self._prepare_geometry()
        self.rebotarm.connect()
        requested = self._gripper_target
        try:
            if self._arm_control_mode == "mit":
                configured = self._arm_group.mode_mit(kp=self._arm_group._mit_kp, kd=self._arm_group._mit_kd)
            else:
                configured = self._arm_group.mode_pos_vel()
            if not configured or (self._has_gripper and not self._gripper_group.mode_mit()):
                raise RuntimeError("切换电机控制模式失败")
            before = self._takeover_measurement(self._arm_group.read_hold_positions())
            self._initial_reference(before)
            self._arm_group.enable(strict=True)
            if self._has_gripper:
                self._gripper_group.enable(strict=True)
                current = self._gripper_group.read_hold_positions(require_enabled=True)
                if requested is None:
                    self.set_gripper_target(current[0])
            measured = self._takeover_measurement(self._arm_group.read_hold_positions(require_enabled=True))
            target = np.clip(measured, self._low, self._high)
            if not self._guard.edge_clear(before, measured) or not self._guard.edge_clear(measured, target):
                pair = self._guard.contact(measured)
                if pair:
                    raise RuntimeError(f"Unsafe takeover path: {pair[0]} / {pair[1]}")
                raise RuntimeError("Unsafe takeover path")
            self._guard.validate(target)
            with self._changed:
                self._reset_for_takeover(measured, target)
                if self._has_gripper:
                    self._last_gripper = current[0]
                self._fault = self.last_error = None
                self._closing = False
                self._running = True
            self.rebotarm.start_control_loop(self._loop_cb)
            self._loop_started = True
        except BaseException:
            self._running = self._loop_started = False
            self._gripper_target = requested
            self.rebotarm.disconnect()
            raise

    def end(self, *, home: bool | None = None) -> None:
        """Return home on a normal exit. On rejection or interruption hold until disconnect."""
        with self._lifecycle:
            self._end(home)

    def _end(self, home):
        with self._changed:
            if not self._running or self._closing:
                return
            self._closing = True
        try:
            if home is None:
                home = self.last_error is None
            if home and not self._fault and not self.rebotarm.temperature_stop_reason:
                self.safe_home()
        finally:
            try:
                # An idle hold tick can be in progress between completion and
                # disconnect. Stop admitting ticks first, then let the writer
                # finish. Never wait here on an e-stop, fault or interrupted move.
                try:
                    with self._changed:
                        drain = (not self._moving and not self._fault
                                 and not self.rebotarm.temperature_stop_reason
                                 and self._servo_thread != threading.get_ident())
                        self._draining = True
                    if drain and not self._servo_free.wait(FEEDBACK_TIMEOUT_S):
                        raise RuntimeError("Timed out finishing the final servo write")
                finally:
                    self.rebotarm.disconnect()
            finally:
                with self._changed:
                    self._gripper_target = None
                    self._cancelled = self._moving
                    self._loop_started = False
                    self._servo_thread = None
                    self._running = self._moving = self._closing = False
                    self._changed.notify_all()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.end(home=None if exc_type is None else False)

    def set_gripper_target(self, pos: float) -> None:
        if not np.isfinite(pos):
            raise ValueError("Invalid gripper motor angle")
        self._gripper_target = float(pos)

    def open_gripper(self) -> None:
        if self._has_gripper:
            self._gripper_group._mit_kp.fill(0)
            self._gripper_group._mit_kd.fill(0)
            pv = self._gripper_group._pv_vlim
            self._gripper_target = float(pv[0]) if pv.size else 0.

    def close_gripper(self) -> None:
        if self._has_gripper:
            self._gripper_target = 0.

    def is_moving(self) -> bool:
        with self._changed:
            return self._session_ok() and self._moving

    def measured_positions(self):
        """Return the servo's latest arm and gripper readings without polling the bus."""
        with self._changed:
            if not self._session_ok() or not self._running:
                raise RuntimeError(self._fault or self.rebotarm.temperature_stop_reason or "Controller not running")
            return self._last_q.copy(), self._last_gripper

    def _session_ok(self):
        """Latch an external stop so it cannot look like an arrival or trigger homing."""
        if (self._running and self._loop_started and not self._fault and not self._closing
                and not self.rebotarm.control_loop_active and not self.rebotarm.temperature_stop_reason):
            cause = getattr(self.rebotarm, "control_loop_error", None)
            self.last_error = self._fault = str(cause) if cause else "Control loop stopped before arrival"
            self._moving = False
            self._changed.notify_all()
        return not self._fault and not self.rebotarm.temperature_stop_reason

    def wait_until_idle(self, timeout: float | None = None) -> bool:
        """Wait for a measured dwell. A caller timeout does not command a new position."""
        if timeout is not None and (not np.isfinite(timeout) or timeout < 0):
            raise ValueError("Invalid timeout")
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._changed:
            while self._session_ok() and self._moving:
                if self._loop_started and not self.rebotarm.control_loop_active:
                    self.last_error = "Control loop stopped before arrival"
                    return False
                remaining = .05 if deadline is None else min(.05, deadline - time.monotonic())
                if remaining <= 0:
                    return False
                self._changed.wait(remaining)
            return not self._cancelled and not self._fault and not self.rebotarm.temperature_stop_reason

    def _allowed(self, homing):
        return (self._running and not self._fault and not self.rebotarm.temperature_stop_reason
                and (not self._loop_started or self.rebotarm.control_loop_active)
                and (homing or not self._closing))

    def _submit(self, build, *, at_rest=False, home_tolerance=None):
        homing = home_tolerance is not None
        with self._planning:
            if not self._allowed(homing):
                self.last_error = self._fault or self.rebotarm.temperature_stop_reason or "Controller not running"
                return False
            try:
                self._prepare_geometry()
                # Planning runs without the servo lock. If an in-flight join is
                # missed, plan again at a future phase, finally at rest.
                for horizon in _JOIN_HORIZONS_S:
                    with self._changed:
                        stream = self._stream
                        join = stream.join(at_rest=at_rest or horizon is None, lookahead=horizon)
                    try:
                        path = build(self._planner, join.start)
                    except ValueError:
                        if join.previous is None or join.phase >= join.previous.duration:
                            raise
                        continue
                    goal = self._planner.pose(path.goal)
                    with self._changed:
                        if not self._allowed(homing) or stream is not self._stream:
                            raise ValueError("Motion session changed during planning")
                        if stream.install(join, path):
                            # Bind the completion rule to a successful install.
                            # A rejected plan must not change a running move.
                            self._home_tolerance = None
                            self._home_threshold = self._arrival_joint_tolerance()
                            if homing:
                                if self._trim.feedback_hold:
                                    self._home_tolerance = min(.01, home_tolerance)
                                else:
                                    self._home_threshold = min(self._home_threshold, .4 * home_tolerance)
                            self._goal_pose = goal
                            self._moving = True
                            self.last_error = None
                            self._changed.notify_all()
                            return True
                raise ValueError("Could not join the current reference safely")
            except (TypeError, ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                with self._changed:
                    self.last_error = self._fault or self.rebotarm.temperature_stop_reason or str(exc)
                return False

    def _plan_home(self, planner, start, parking, limits):
        return planner.joints(start, [parking], limits=limits, detour=True)

    def safe_home(self, max_vel: float = .5, send_freq: float = 50., settle_thresh: float = .01,
                  timeout: float = 15.) -> None:
        """Park inside the zero tolerance without pushing J2/J3 onto their hard stops."""
        if not self._allowed(True):
            return
        values = [max_vel, send_freq, settle_thresh, timeout]
        if not np.isfinite(values).all() or min(values) <= 0.:
            raise ValueError("Expected positive finite homing settings")
        failure = self._return_home(max_vel, settle_thresh, timeout)
        if failure:
            self._stop_fault(failure)

    def _return_home(self, max_vel=.5, settle_thresh=.01, timeout=None):
        """Execute a checked joint return. The caller owns recovery or shutdown."""
        tolerance = min(.01, settle_thresh)
        parking = parking_pose(self.dynamics.variant, settle_thresh)
        with self._changed:
            if not self._moving and np.max(np.abs(self._last_q)) < tolerance:
                if not self._trim.feedback_hold:
                    return
                # Keep a stationary in-band command stationary, but still
                # require fresh, sustained confirmation before shutdown.
                if np.max(np.abs(self._stream.ref.q)) <= tolerance:
                    parking = self._stream.ref.q.copy()
        speed = np.minimum(max_vel, self._limits[0])
        limits = (speed, *self._limits[1:])
        duration = 0.

        def home(planner, start):
            nonlocal duration
            path = self._plan_home(planner, start, parking, limits)
            duration = path.duration
            return path

        if not self._submit(home, at_rest=True, home_tolerance=settle_thresh):
            return
        arrived = self.wait_until_idle(duration + 15. if timeout is None else timeout)
        with self._changed:
            if self._fault or self.rebotarm.temperature_stop_reason:
                return
            if not arrived:
                return self.last_error or "Homing timeout"
            if self._trim.feedback_hold and (
                    self._moving or not np.array_equal(self._q_target, parking)
                    or not in_home_window(self._last_q, self._arrival_v, tolerance)):
                return "Home no longer confirmed by latest feedback"

    @staticmethod
    def _target(planner, start, xyz, rpy):
        if not np.isfinite(xyz).all():
            raise ValueError("Non-finite Cartesian coordinates")
        if all(x is None for x in rpy):
            return pin.SE3(planner.pose(start.q).rotation, np.array(xyz, dtype=float))
        if any(x is None for x in rpy) or not np.isfinite(rpy).all():
            raise ValueError("Supply all three finite RPY angles or omit all three")
        return pos_rot_to_se3(np.asarray(xyz, dtype=float), roll=rpy[0], pitch=rpy[1], yaw=rpy[2])

    def move_to_ik(self, x: float, y: float, z: float, roll: float = 0., pitch: float = 0.,
                   yaw: float = 0.) -> bool:
        """Legacy 6D IK in metres and radians, now executed with a smooth joint trajectory."""
        return self.move_to_pose(x, y, z, roll, pitch, yaw)

    def move_to_pose(self, x, y, z, roll=None, pitch=None, yaw=None, *,
                     duration=None, position_only=False) -> bool:
        """Point-to-point IK. Omit RPY to preserve orientation, or request free orientation."""
        def build(planner, start):
            if position_only and any(a is not None for a in (roll, pitch, yaw)):
                raise ValueError("Do not specify RPY for position-only IK")
            target = self._target(planner, start, (x, y, z), (roll, pitch, yaw))
            return planner.pose_path(start, target, duration, position_only=position_only)
        return self._submit(build)

    def move_to_traj(self, x: float, y: float, z: float, roll: float = 0., pitch: float = 0.,
                     yaw: float = 0., duration: float = 2.) -> bool:
        """Legacy SE(3) geodesic. Check every CLIK result before accepting."""
        def build(planner, start):
            target = self._target(planner, start, (x, y, z), (roll, pitch, yaw))
            seconds = duration
            if seconds <= 0:
                seconds = max(1., np.linalg.norm(target.translation - planner.pose(start.q).translation) / .1)
            return planner.cartesian(start, target, seconds, linear=False, tracker=track_trajectory,
                                     lead_s=self._posvel_lead_s)
        return self._submit(build, at_rest=True)

    def move_linear_pose(self, x, y, z, roll=None, pitch=None, yaw=None, *, duration=None) -> bool:
        """Straight XYZ, with fixed orientation or shortest SO(3) interpolation. No detour."""
        def build(planner, start):
            target = self._target(planner, start, (x, y, z), (roll, pitch, yaw))
            return planner.cartesian(start, target, duration, linear=True, tracker=track_trajectory,
                                     lead_s=self._posvel_lead_s)
        return self._submit(build, at_rest=True)

    def follow_joint_trajectory(self, waypoints, *, duration=None) -> bool:
        """Blend a sequence of six-angle waypoints (radians) with continuous q, dq and ddq."""
        return self._submit(lambda p, s: p.joints(s, waypoints, duration))

    def _stop_fault(self, reason):
        with self._changed:
            self._fault = self.last_error = str(reason)
            self._moving = False
            self._changed.notify_all()
        # A temperature trip owns the protected return/disarm sequence.
        self.rebotarm.stop_control_loop()
        if not self.rebotarm.temperature_stop_reason:
            self.rebotarm.disable_all()

    def _arrival_velocity(self, q, velocity, dt):
        return self._filtered_v

    def _advance_reference(self, dt, q, velocity):
        """Run under the condition, after the fresh feedback and geometry checks."""
        return self._stream.advance(dt, q)

    def _playback(self, dt):
        if not np.isfinite(dt) or not 0 < dt <= self._period + FEEDBACK_TIMEOUT_S:
            raise RuntimeError("Control cycle timeout")
        if self._takeover:
            self._takeover = False
            return self._last_q, np.zeros(6)
        q, velocity = self._arm_group.read_motion_feedback(max_age=FEEDBACK_TIMEOUT_S)
        gripper = (self._gripper_group.read_motion_feedback(max_age=FEEDBACK_TIMEOUT_S)
                   if self._has_gripper else None)
        q, velocity = self._check_playback_feedback(q, velocity, dt)
        age = self._arm_group.motion_feedback_age
        # Smooth the noisy posture used by gravity compensation, but never
        # filter measurements used for limit, stale-frame or collision checks.
        # Velocity predicts the change during this tick. Cap prediction error
        # even if a drive reports a biased or repeated velocity sample.
        self._feedback_shift = np.clip(np.minimum(.015, age) * velocity, -.015, .015)
        prediction = self._gravity_q + dt * velocity
        self._gravity_q = q + np.clip(np.exp(-dt / .035) * (prediction - q), -.0005, .0005)
        self._filtered_v += -np.expm1(-dt / .025) * (velocity - self._filtered_v)
        with self._changed:
            self._arrival_v = self._arrival_velocity(q, velocity, dt)
            self._last_q = q
            if gripper is not None:
                self._last_gripper = gripper[0][0]
            ref = self._advance_reference(dt, q, velocity)
            stream = self._stream
            if np.any(ref.q < self._low - 1e-10) or np.any(ref.q > self._high + 1e-10):
                raise RuntimeError("Command joint limit")
            self._q_target = np.clip(ref.q, self._low, self._high)
            self._qd_target, self._qdd_target = ref.v, ref.a
            if stream.path is not None:
                self._packet_speed = stream.path.speed_limit
                self._path_peak_speed = stream.path.peak_speed
            self._rest = stream.path is None or stream.at_endpoint
            if self._moving and stream.at_endpoint and (self._trim.feedback_hold or self._trim.frozen):
                joint_error = ref.q - q
                if self._home_tolerance is not None:
                    stream.settled_home(dt, q, self._arrival_v, self._home_tolerance)
                else:
                    pin.framesForwardKinematics(self._model, self._control_data, pad_q_for_model(self._model, q, 6))
                    tcp = self._control_data.oMf[self._end_frame_id]
                    error = np.linalg.norm(tcp.translation - self._goal_pose.translation)
                    angle = np.linalg.norm(pin.log3(tcp.rotation.T @ self._goal_pose.rotation))
                    stream.settled(dt, np.max(abs(joint_error)), np.max(abs(self._arrival_v)),
                                   error * 1000., angle, self._home_threshold)
                if self._trim.feedback_hold:
                    self._trim.observe_arrival(stream.dwell, joint_error, self._home_threshold)
        return q, self._filtered_v

    def _check_playback_feedback(self, q, velocity, dt):
        """Strict checks for position hold and automatic motion."""
        q = self._checked_measurement(q)
        if np.shape(velocity) != (6,) or not np.isfinite(velocity).all() or np.any(abs(velocity) > self._model.velocityLimit[:6]):
            raise RuntimeError("Invalid drive velocity")
        # Several missed frames can cover more distance than one control tick.
        age = self._arm_group.motion_feedback_age
        if self._previous_age is not None:
            span = np.maximum(dt, dt + self._previous_age - age)
            if np.any(abs(q - self._last_q) > self._model.velocityLimit[:6] * span + np.deg2rad(.2)):
                raise RuntimeError("Encoder displacement exceeds physical joint speed")
        self._previous_age = age
        distance = np.linalg.norm(q - self._last_checked)
        if distance >= .0002:
            pair = self._guard.contact(q)
            if pair:
                raise RuntimeError(f"Measured arm in collision: {pair[0]} / {pair[1]}")
            if distance > RESOLUTION and not self._guard.edge_clear(self._last_checked, q):
                raise RuntimeError("Measured arm in collision")
            self._last_checked = q.copy()
        return q, velocity

    def _after_command(self, dt):
        """Optional non-blocking telemetry, after all writes succeeded."""

    def _send_arm_mit(self, dt, q, velocity):
        measured = self._gravity_q if self._running else q
        kp, kd = self._arm_group._mit_kp, self._arm_group._mit_kd
        motor = None
        if self._drive is not None and self._running:
            stream = self._stream
            terminal = (self._rest or stream.path is None
                        or stream.path.duration - stream.phase < .10)
            kp, kd, motor = self._drive.command(dt, self._arm_group, q, self._qd_target,
                                                self._qdd_target, terminal=terminal)
        tau = self.dynamics.torque(measured, self._q_target, self._qd_target, self._qdd_target,
                                   gravity=self._use_gravity_ff, motor_torque=motor)
        if self._cartesian_damping is not None and velocity is not None:
            tau += compute_cartesian_damping_torque(
                self._model, self._control_data, self._end_frame_id,
                pad_q_for_model(self._model, q, self._n), velocity,
                self._cartesian_damping, self._cartesian_damping_torque_limit)
        self._mit_feedforward = tau
        if self._running:
            kp = self._start_blend.apply(kp, dt)
            if self._trim.base is not None:
                self._trim.base.set_damping(self.dynamics.base_inertia(self._q_target), kp[0], kd[0])
            tau = self._trim.update(dt, self._rest, self._q_target - measured - self._feedback_shift, velocity,
                                    kp, tau, self._qd_target, self._path_peak_speed,
                                    encoder_error=self._q_target[0] - self._last_q[0])
        tau = np.clip(tau, -self.dynamics.limits, self.dynamics.limits)
        self._arm_group.send_mit(self._q_target, vel=self._qd_target,
                                 kp=kp, kd=kd,
                                 tau=tau, strict=True)
        self._mit_command = tau

    def _loop_cb(self, _: RebotArm, dt: float) -> None:
        with self._changed:
            if self._draining:
                return
            self._servo_thread = threading.get_ident()
            self._tick_stamp = time.perf_counter()
            self._servo_free.clear()
        try:
            if self._running:
                q, velocity = self._playback(dt)
            else:
                # Support direct damping evaluation on an unconnected group.
                q, velocity = self._damping_feedback()
            if self._arm_control_mode == "mit":
                self._send_arm_mit(dt, q, velocity)
            else:
                speed = self._packet_speed
                if self._running:
                    speed = self._start_blend.apply(speed, dt, speed=True)
                self._arm_group.send_pos_vel(self._q_target, vlim=speed, strict=True)
            if self._has_gripper and self._gripper_target is not None:
                self._gripper_group.send_mit(np.array([self._gripper_target]),
                                             kp=self._gripper_group._mit_kp, kd=self._gripper_group._mit_kd,
                                             strict=True)
            if self._running:
                self._after_command(dt)
                # Do not let safe_home()/wait_until_idle() disconnect the bus
                # while this tick still owes the arm or gripper a packet.
                with self._changed:
                    if self._moving and self._stream.path is None:
                        self._moving = False
                        self._changed.notify_all()
        except Exception as exc:
            if not self._running:
                raise
            self._stop_fault(exc)
        finally:
            self._servo_free.set()

    def _damping_feedback(self):
        q = self._arm_group.get_feedback_positions()
        previous, self._damping_sample = self._damping_sample, None
        if q is None or not np.isfinite(q).all():
            if self._use_gravity_ff:
                raise RuntimeError("Missing feedback")
            return self._q_target, None
        now = time.monotonic()
        self._damping_sample = now, q.copy()
        velocity = (q - previous[1]) / (now - previous[0]) if previous is not None and now > previous[0] else None
        return q, velocity
