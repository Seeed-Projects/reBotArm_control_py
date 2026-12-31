"""Capture the 3/4 raw writer and measured parking packets with no device access."""
import json
import threading
import time
from unittest.mock import Mock

import numpy as np
import pytest

from example import b601_exit, b601_joints
from example.b601_joint_return import JointReturn
from reBotArm_control_py.actuator import RebotArm


@pytest.mark.parametrize("mit", [True, False])
@pytest.mark.parametrize("ending", ["q", "Ctrl+C", "EOF", "drive fault", "missing frame"])
def test_joint_return_uses_same_writer_and_new_zero_feedback(monkeypatch, tmp_path, mit, ending):
    monkeypatch.chdir(tmp_path)
    robot = RebotArm("rebotarm_rs.yaml")
    arm, grip = robot.arm, robot.gripper
    sample = np.deg2rad([-.2, .4, .6, .1, 0., .1])
    events = []
    writer = []
    old_frame = []

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected hardware access or mode change")

    def start(callback):
        assert not writer
        writer.append(callback)
        robot._running = True
        robot._ctrl_thread = threading.current_thread()

    def read(**kwargs):
        if ending == "missing frame":
            raise RuntimeError("stale feedback")
        for name in arm.joint_names:
            arm._motion_frames[name] = len(events), time.monotonic()
        if events and np.all(events[-2][1] == 0.) and not old_frame:
            old_frame.append(len(events))
            arm._motion_frames["joint3"] = 0, time.monotonic() - .01
        return sample.copy(), np.zeros(6)

    def send(group):
        def capture(q, **kwargs):
            events.append((group, q.copy(), kwargs))
        return capture

    def prompt(_):
        writer[0](robot, 1. / robot.rate)
        if len(events) == 2:
            return "30 0 0 0 0 0 9"
        if ending == "Ctrl+C":
            raise KeyboardInterrupt
        if ending == "EOF":
            raise EOFError
        if ending == "drive fault":
            robot.control_loop_error = RuntimeError(ending)
        return "q"

    def create(*args, **kwargs):
        parking = JointReturn(*args, **kwargs)
        monkeypatch.setattr(parking._changed, "wait", lambda *_: writer[0](robot, 1. / robot.rate))
        return parking

    monkeypatch.setattr("example.b601_joint_return.JointReturn", create)
    monkeypatch.setattr("builtins.input", prompt)
    monkeypatch.setattr(b601_exit, "_retry", forbidden)
    monkeypatch.setattr(robot, "_make_controller", forbidden)
    monkeypatch.setattr(robot, "connect", Mock())
    monkeypatch.setattr(robot, "enable_all", Mock())
    monkeypatch.setattr(robot, "start_control_loop", start)
    monkeypatch.setattr(robot, "disconnect", lambda: events.append(("disconnect",)))
    monkeypatch.setattr(arm, "read_hold_positions", lambda **_: sample.copy())
    monkeypatch.setattr(grip, "read_hold_positions", lambda **_: np.array([.04]))
    monkeypatch.setattr(arm, "read_motion_feedback", read)
    monkeypatch.setattr(grip, "read_motion_feedback", lambda **_: (np.array([.05]), np.zeros(1)))
    mode = "mit" if mit else "pos_vel"
    for g in (arm, grip):
        for name in ("mit", "pos_vel"):
            monkeypatch.setattr(g, "mode_" + name, Mock(return_value=True) if name == mode else forbidden)
            monkeypatch.setattr(g, "send_" + name, send(g) if name == mode else forbidden)

    if ending in ("drive fault", "missing frame"):
        with pytest.raises(RuntimeError, match="drive fault|stale feedback"):
            b601_joints.run(robot, mit=mit)
        assert len(events) == 5 and events[-1] == ("disconnect",)
        return
    b601_joints.run(robot, mit=mit)
    robot.enable_all.assert_called_once()
    assert events[-1] == ("disconnect",)
    assert all(event[0] is (arm if i % 2 == 0 else grip) for i, event in enumerate(events[:-1]))
    np.testing.assert_allclose(np.rad2deg(events[2][1]), [30, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(events[4][1], sample)
    assert ("tau" in events[4][2]) == mit
    assert old_frame and len(events) - old_frame[0] >= 5
    np.testing.assert_array_equal(events[-3][1], 0.)
    np.testing.assert_allclose([e[1] for e in events[5:-1:2]], .05)
    path, = (tmp_path / "logs/b601_shapes").glob("*.home.json")
    info = json.loads(path.read_text())
    assert info["exit_command"] == ending and info["home_confirmed"] and info["home"]["zero_sent"]
