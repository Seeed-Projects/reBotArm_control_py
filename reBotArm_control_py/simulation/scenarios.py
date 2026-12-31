"""Deterministic B601 motion requests. The first 17 cases cover normal operation."""
from dataclasses import dataclass, replace

import numpy as np
import pinocchio as pin

from ..kinematics import pad_q_for_model
from .plant import SimulationOptions


_OPTIONS = SimulationOptions(drive_encoder_std=4.e-6, drive_velocity_std=1.e-4)


@dataclass(frozen=True)
class Case:
    name: str
    kind: str
    start: np.ndarray
    goals: tuple = ()
    duration: float | None = None
    events: tuple = (0.,)
    options: SimulationOptions = _OPTIONS
    offset: tuple | None = None

    @property
    def legacy(self):
        return self.kind in ("ik", "traj", "hold")


def cases(variant):
    sign = 1 if variant == "rs" else -1

    def angles(*q):
        return sign * np.array(q)

    main = angles(.15, .77, 1.24, -.25, .25, -.22)
    upper = angles(-.35, 1.18, 1.72, .45, -.44, .32)
    small = main + angles(.12, .08, -.1, .07, -.1, .13)
    large = main + angles(.75, .36, -.30, .60, .40, -.40)
    far = main + angles(.60, .30, -.35, .40, .32, -.28)
    back = main + angles(-.30, .10, .15, -.15, .14, .25)
    near = angles(.45537052, .78941334, 1.68707681, -.11874039, -.58585772, -.7267574)
    adjacent = near + angles(-.08, -.05, -.025, -.04, .07, -.08)
    return [
        Case("startup", "hold", main, events=(), options=replace(_OPTIONS, initial_hold_ratio=0.)),
        Case("small", "ik", main, (small,)),
        Case("large", "ik", main, (large,)),
        Case("xyz", "position", upper, offset=(-.05, -.015, .02)),
        Case("line", "linear", main, duration=1.5, offset=(.025, -.03, .035)),
        Case("pose_line", "linear", main, (far,), 2.),
        Case("retarget", "pose", main, (small, far, back), events=(0., .32, .82)),
        Case("roundtrip", "joints", main, (small, main, small, main)),
        Case("reverse", "pose", main, (far, back), events=(0., .54)),
        Case("limit", "ik", angles(.1, .28, 1.1, -.18, .22, -.12),
             (angles(.15, .03, 1.24, -.25, .25, -.22),)),
        Case("singular", "ik", adjacent, (near,)),
        Case("fine", "linear", upper, duration=2.5, offset=(.001, 0., -.001)),
        Case("timed", "traj", main, (far,), 2.),
        Case("gravity", "hold", upper, events=()),
        Case("crossing", "joints", main, (small, back, small)),
        Case("payload", "traj", main, (far,), 2., options=replace(_OPTIONS, payload_kg=.15)),
        Case("delay", "traj", main, (far,), 2., options=replace(_OPTIONS, delay_steps=6, encoder_std=.00015)),
    ]


def fk(model, data, frame, q):
    pin.framesForwardKinematics(model, data, pad_q_for_model(model, q, 6))
    return data.oMf[frame].copy()


def poses(sim, case):
    """Desired poses are independent of the controller's IK result."""
    data = sim.model.createData()
    frame = sim.model.getFrameId(sim.end_effector_frame)
    start = fk(sim.model, data, frame, case.start)
    if case.offset is not None:
        return start, [pin.SE3(start.rotation, start.translation + np.asarray(case.offset))]
    return start, [fk(sim.model, data, frame, q) for q in case.goals] or [start]


def submit(controller, case, targets, index=0):
    pose = targets[index]
    xyz, angles = pose.translation, pin.rpy.matrixToRpy(pose.rotation)
    if case.kind == "ik":
        return controller.move_to_ik(*xyz, *angles)
    if case.kind == "pose":
        return controller.move_to_pose(*xyz, *angles, duration=case.duration)
    if case.kind == "position":
        return controller.move_to_pose(*xyz, position_only=True)
    if case.kind == "traj":
        return controller.move_to_traj(*xyz, *angles, duration=case.duration)
    if case.kind == "linear":
        rpy = [] if case.offset is not None else angles
        return controller.move_linear_pose(*xyz, *rpy, duration=case.duration)
    if case.kind == "joints":
        return controller.follow_joint_trajectory(case.goals, duration=case.duration)
    raise ValueError(f"Unknown motion kind {case.kind}")


# Deliberately unsafe goals for *rejection* tests, not for playback.
COLLISIONS = {
    "rs": {
        "ground": [2.57483, 2.55672, .84153, -1.42057, 1.31057, -2.01451],
        "self": [-.76120, 2.74968, .28021, .32133, .98502, -2.12701],
    },
    "dm": {
        "ground": [-1.22456, -2.72250, -1.40286, .79972, 1.01773, -1.71173],
        "self": [-.52562, -2.92399, -.17728, 1.27696, -.90951, -2.21708],
    },
}
