"""Measured RS return for the raw MIT and POS_VEL consoles (examples 3 and 4)."""
import threading
import time

import numpy as np

from reBotArm_control_py.actuator.rebotarm import FEEDBACK_TIMEOUT_S
from reBotArm_control_py.controllers.b601 import feedback_bounds, validate_profile
from reBotArm_control_py.controllers.guided_home import GuidedHome, HOME_TOLERANCE
from reBotArm_control_py.controllers.measured_motion import HomeUnconfirmed
from reBotArm_control_py.dynamics.motion import MotionDynamics
from reBotArm_control_py.trajectory.collision import CollisionChecker


class JointReturn:
    """Take over the existing writer on request. Never reconnect or change modes."""

    def __init__(self, robot, *, mit):
        self.robot, self.mit = robot, mit
        # Model loading is finished before connect. The planner and the servo
        # use separate geometry buffers while the writer maintains the hold.
        self._guard = CollisionChecker(robot.urdf_path)
        self._planner = CollisionChecker(robot.urdf_path)
        model = self._guard.model
        validate_profile(robot.arm, robot.end_effector_frame, "rs")
        if list(model.names)[1:7] != robot.arm.joint_names or not model.existFrame("gripper_end"):
            raise ValueError("RS 模型和关节配置不匹配")
        self._low, self._high = feedback_bounds(model, "rs")
        self._dynamics = MotionDynamics(model) if mit else None
        self._changed = threading.Condition()
        self._hold_requested = self.home_confirmed = False
        self._target = self._gripper = self._plan = self._last_q = None
        self._last_write = None
        self.home_issue = None
        self.home_attempts = 0
        self.last_home = None

    def check_operator_session(self):
        robot = self.robot
        reason = robot.temperature_stop_reason or robot.control_loop_error
        if reason or not robot.control_loop_active or not robot._running:
            raise RuntimeError(str(reason or "控制循环已停止，未确认回零"))
        if self._last_write is not None and time.monotonic() - self._last_write > FEEDBACK_TIMEOUT_S:
            raise RuntimeError("回零控制循环超时")

    def hold_for_operator(self):
        with self._changed:
            self.check_operator_session()
            self._hold_requested = True
            deadline = time.monotonic() + 2. * FEEDBACK_TIMEOUT_S
            while self._hold_requested:
                self.check_operator_session()
                if time.monotonic() >= deadline:
                    raise RuntimeError("未收到保持指令写入确认")
                self._changed.wait(.01)
            self.check_operator_session()

    def return_for_operator(self):
        with self._changed:
            self.check_operator_session()
            self.home_attempts += 1
            start = self._target.copy()
        if not self._planner.edge_clear(start, np.zeros(6)):
            raise HomeUnconfirmed("直接回零路径未通过模型碰撞检查")
        plan = GuidedHome(start, self.robot.rate)
        with self._changed:
            self.check_operator_session()
            self._plan = self.last_home = plan
            try:
                while not plan.finished:
                    self.check_operator_session()
                    self._changed.wait(.01)
                self.check_operator_session()
                if not plan.confirmed:
                    raise HomeUnconfirmed(plan.issue)
                self.home_confirmed = True
            finally:
                self._plan = None

    def tick(self, dt):
        """Return False while the original manual command still owns this tick."""
        if self._target is None and not self._hold_requested:
            return False
        robot = self.robot
        q, _ = robot.arm.read_motion_feedback(max_age=FEEDBACK_TIMEOUT_S)
        grip = (robot.gripper.read_motion_feedback(max_age=FEEDBACK_TIMEOUT_S)[0]
                if robot.has_gripper else None)
        frames = robot.arm._motion_frames
        stamps = tuple(frames[name][1] for name in robot.arm.joint_names)
        outside = (q < self._low) | (q > self._high)
        if np.any(outside & (np.abs(q) > HOME_TOLERANCE)):
            raise RuntimeError("回零实测关节角超出模型范围")
        previous = self._last_q if self._last_q is not None else q
        if not self._guard.edge_clear(previous, q):
            raise RuntimeError("回零实测路径存在模型接触")
        self._last_q = q.copy()
        with self._changed:
            holding = self._hold_requested
            plan = self._plan
            if holding:
                self._target = np.clip(q, self._guard.low, self._guard.high)
                if not self._guard.edge_clear(q, self._target):
                    raise RuntimeError("保持路径存在模型接触")
                self._gripper = grip
            elif plan is not None:
                self._target = plan.advance(dt, q)
            target = self._target
        if self.mit:
            limits = self._dynamics.limits
            tau = np.clip(self._dynamics.gravity(q), -limits, limits)
            robot.arm.send_mit(target, tau=tau, strict=True)
            if grip is not None:
                robot.gripper.send_mit(self._gripper, strict=True)
        else:
            robot.arm.send_pos_vel(target, strict=True)
            if grip is not None:
                robot.gripper.send_pos_vel(self._gripper, strict=True)
        with self._changed:
            self._last_write = time.monotonic()
            if holding:
                self._hold_requested = False
                self._changed.notify_all()
            elif plan is not None and plan is self._plan:
                plan.written(self._last_write, q, stamps)
                if plan.finished:
                    self._changed.notify_all()
        return True
