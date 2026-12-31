"""Offline A control for c3a958d. A simulation adapter, never a motor controller.

Use the SDK solvers with the original stopping tolerances. Reproduce the
original step target or 10 ms zero-order hold, including duration / len(pts).
No scheduling noise is added to penalize the original sender thread.
"""
import numpy as np
import pinocchio as pin

from ..kinematics import pad_q_for_model, solve_ik
from ..kinematics.inverse_kinematics import IKParams
from ..trajectory import CLIKParams, TrajPlanParams, plan_cartesian_geodesic_trajectory, track_trajectory
from .plant import SimulatedArm
from .scenarios import fk


class LegacyPlayback:
    def __init__(self, sim, mode, case, target):
        if not isinstance(sim, SimulatedArm) or not case.legacy:
            raise ValueError("Legacy comparison only accepts a supported in-memory simulation")
        model = sim.model
        frame = model.getFrameId(sim.end_effector_frame)
        self.data = model.createData()
        self.tick = 0
        self.interval = 1.
        self.points = [case.start]
        if case.kind != "hold":
            q = pad_q_for_model(model, case.start, 6)
            target = pin.SE3(pin.rpy.rpyToMatrix(pin.rpy.matrixToRpy(target.rotation)), target.translation)
            result = solve_ik(model, self.data, frame, target, q, IKParams(max_iter=200),
                              controlled_joints=6, max_step=None)
            if not result.success:
                raise ValueError("Legacy IK failed")
            self.points = [result.q]
            if case.kind == "traj":
                start = fk(model, self.data, frame, q)
                end = fk(model, self.data, frame, result.q)
                curve = plan_cartesian_geodesic_trajectory(start, end, case.duration, TrajPlanParams(dt=.01))
                params = CLIKParams(max_iter=200, tolerance=1e-4, damping=1e-6, step_size=.8)
                tracked = track_trajectory(model, frame, curve.trajectory, q, params, null_gain=.1,
                                           controlled_joints=6)
                if not tracked or not all(p.ik_success for p in tracked):
                    raise ValueError("Legacy CLIK has an invalid sample")
                self.points = [p.q[:6].copy() for p in tracked]
                self.interval = case.duration / len(self.points)
        sim.connect()
        if mode == "mit":
            sim.arm.mode_mit()
        else:
            sim.arm.mode_pos_vel()
        sim.arm.enable()
        sim.start_control_loop(self.step)

    def step(self, sim, dt):
        index = min(len(self.points) - 1, int((self.tick * dt + 1.e-12) / self.interval))
        self.tick += 1
        q = self.points[index]
        if sim.arm.mode == "mit":
            feedback = pad_q_for_model(sim.model, sim.feedback[0], 6)
            gravity = pin.computeGeneralizedGravity(sim.model, self.data, feedback)
            sim.arm.send_mit(q, vel=np.zeros(6), tau=gravity[:6])
        else:
            sim.arm.send_pos_vel(q)
