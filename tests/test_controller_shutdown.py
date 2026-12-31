"""Exercise the last HOME packet with a paused writer. No device or plant."""
import csv
import io
import threading

import numpy as np
import pytest

from example.b601_drawing import DrawingController, Recorder
from reBotArm_control_py.actuator import RebotArm
from reBotArm_control_py.controllers.b601 import StopBlend


@pytest.mark.parametrize("action", ["normal", "failed_write", "stop", "idle_tick"])
def test_home_notifications_follow_the_last_write(monkeypatch, action):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected device access")

    monkeypatch.setattr(RebotArm, "connect", forbidden)
    monkeypatch.setattr(RebotArm, "_make_controller", forbidden)
    arm = RebotArm("rebotarm_rs.yaml", rate=250.)
    ctrl = DrawingController(arm)
    q = np.array([0., .005, .005, 0., 0., 0.])
    # Encoders of the last HOME sample, 2026-12-30 12:24:19.
    measured = np.array([1, 18, 22, 8, -4, -4]) * (2. * np.pi / 16384.)
    ctrl._prepare_geometry()
    ctrl._reset(q)
    ctrl._last_q = measured.copy()
    ctrl._start_blend = StopBlend(q, q, ctrl._limits)
    ctrl._running, ctrl._takeover = True, False
    ctrl.set_gripper_target(0.)
    fp = io.StringIO()
    ctrl.recorder = Recorder(ctrl, None, fp)
    ctrl.recorder.step = "HOME"
    arm.arm.motion_feedback_age = np.zeros(6)
    monkeypatch.setattr(arm.arm, "read_motion_feedback", lambda **kw: (measured.copy(), np.zeros(6)))
    monkeypatch.setattr(arm.gripper, "read_motion_feedback", lambda **kw: None)
    ready, finish, done = threading.Event(), threading.Event(), threading.Event()
    events = []
    monkeypatch.setattr(arm, "disable_all", lambda: events.append("disable"))

    def disconnect():
        events.append("disconnect")
        arm.stop_control_loop()

    def gripper(*args, **kwargs):
        if ctrl._stream.path is None and (action != "idle_tick" or not ctrl._moving):
            ready.set()
            if not finish.wait(2.):
                raise RuntimeError("test writer timed out")
            if action == "failed_write":
                raise RuntimeError("failed gripper write")
        with arm.gripper._command():
            events.append("gripper")

    monkeypatch.setattr(arm, "disconnect", disconnect)
    monkeypatch.setattr(arm.arm, "send_mit", lambda *a, **kw: events.append("arm"))
    monkeypatch.setattr(arm.gripper, "send_mit", gripper)
    assert ctrl.follow_joint_trajectory([q])
    ctrl._stream.phase = ctrl._stream.path.duration
    ctrl._stream.dwell = .151997
    arm._running = True

    def ticks():
        for _ in range(4 if action == "idle_tick" else 3):
            ctrl._loop_cb(arm, .004)

    arm._ctrl_thread = threading.Thread(target=ticks)
    arm._ctrl_thread.start()
    assert ready.wait(2.)
    if action == "idle_tick":
        assert ctrl.wait_until_idle(0.)
        closer = threading.Thread(target=lambda: (ctrl.end(home=False), done.set()))
        closer.start()
        assert not done.wait(.01)
    else:
        assert not ctrl.wait_until_idle(0.)
        if action == "stop":
            arm._running = False  # only the cancelled servo writer must be rejected
    finish.set()
    arm._ctrl_thread.join(2.)
    assert not arm.control_loop_active
    if action == "idle_tick":
        closer.join(2.)
        assert done.is_set()
    else:
        ctrl.end(home=False)
    assert events[-1] == "disconnect" and not arm._connected
    if action in ("normal", "idle_tick"):
        assert ctrl.last_error is None and events[-2] == "gripper"
        ctrl.recorder.flush()
        last = list(csv.DictReader(io.StringIO(fp.getvalue())))[-1]
        assert last["step"] == "HOLD" and float(last["arrival_dwell_s"]) >= .16
    else:
        assert "disable" in events
        assert ctrl.last_error == ("Stopped control loop" if action == "stop" else "failed gripper write")
