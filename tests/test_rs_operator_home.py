"""Recorded encoder values, planner checks and writer handshakes. No device or plant."""
import csv
import io
import json
import signal
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from example import b601_drawing as drawing, b601_exit as console
from reBotArm_control_py.actuator import RebotArm
from reBotArm_control_py.controllers.b601 import StopBlend, parking_pose
from reBotArm_control_py.controllers.measured_motion import HomeUnconfirmed
from reBotArm_control_py.trajectory.stream import ARRIVAL_SPEED, HOME_DWELL

PARK = parking_pose("rs", .01)
# Final encoder counts of the 2026-12-30 13:02 case 15 run.
MEASURED = np.array([-5, 17, 23, 6, -1, -2]) * (2. * np.pi / 16384.)
# Feedback and command midway along BASE_E1 in the same run.
EDGE_Q = np.array([-.004601942, 2.014178276, 1.754161, -1.310442805, -.00076699, -.002300971])
EDGE_REF = np.array([.001798238, 2.012792318, 1.75154945, -1.309553458, -6.e-9, .001798242])


@pytest.fixture
def live(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected device access")

    for name in ("connect", "_make_controller", "start_control_loop", "disconnect"):
        monkeypatch.setattr(RebotArm, name, forbidden)
    arm = RebotArm("rebotarm_rs.yaml", rate=250.)
    ctrl = drawing.DrawingController(arm)
    ctrl._prepare_geometry()
    ctrl._reset(PARK)
    ctrl._start_blend = StopBlend(PARK, PARK, ctrl._limits)
    ctrl._running = ctrl._loop_started = arm._running = True
    ctrl._takeover = False
    arm._ctrl_thread = threading.current_thread()
    ctrl.set_gripper_target(0.)
    state = SimpleNamespace(q=MEASURED.copy(), v=np.zeros(6), writes=[])
    ctrl._last_q = state.q.copy()
    arm.arm.motion_feedback_age = np.zeros(6)
    monkeypatch.setattr(arm.arm, "read_motion_feedback", lambda **kw: (state.q.copy(), state.v.copy()))
    monkeypatch.setattr(arm.gripper, "read_motion_feedback", lambda **kw: None)
    monkeypatch.setattr(arm.arm, "send_mit", lambda q, **kw: state.writes.append(q.copy()))
    monkeypatch.setattr(arm.gripper, "send_mit", lambda *a, **kw: state.writes.append("gripper"))
    monkeypatch.setattr(arm, "disable_all", lambda: state.writes.append("disable"))
    # Service each condition wait synchronously using a fixed encoder record.
    monkeypatch.setattr(ctrl._changed, "wait", lambda *a, **kw: ctrl._loop_cb(arm, ctrl._period))
    return ctrl, arm, state


def test_recorded_j3_residual_only_qualifies_for_home(live):
    ctrl, arm, state = live
    log = io.StringIO()
    ctrl.recorder = drawing.Recorder(ctrl, None, log)
    actual, ref = (ctrl.recorder.pose(q).translation.copy() for q in (MEASURED, PARK))
    assert 2.2 < 1.e3 * np.linalg.norm(actual - ref) < 2.4
    assert np.rad2deg(MEASURED[2] - PARK[2]) == pytest.approx(.2189, abs=.0001)
    # An ordinary move to the very same target must retain the drawing checks.
    assert ctrl.follow_joint_trajectory([PARK])
    ctrl._stream.phase = ctrl._stream.path.duration
    for _ in range(60):
        ctrl._loop_cb(arm, .004)
    assert ctrl.is_moving() and ctrl._stream.dwell == 0.
    ctrl.recorder.step = "HOME"
    ctrl.return_for_operator()
    assert not ctrl.is_moving() and ctrl.home_confirmed and not ctrl.last_error
    assert ctrl._stream.dwell >= HOME_DWELL
    assert state.writes[-1] == "gripper"
    np.testing.assert_array_equal(state.writes[-2], PARK)
    ctrl.recorder.flush()
    last = list(csv.DictReader(io.StringIO(log.getvalue())))[-1]
    assert last["step"] == "HOLD" and float(last["arrival_dwell_s"]) >= HOME_DWELL
    assert ctrl.follow_joint_trajectory([PARK])
    assert ctrl._home_tolerance is None
    ctrl._stream.phase = ctrl._stream.path.duration
    for _ in range(60):
        ctrl._loop_cb(arm, .004)
    assert ctrl.is_moving() and ctrl._stream.dwell == 0.


@pytest.mark.parametrize("bad", ["joint", "speed", "gap", "tighter", "nan"])
def test_park_requires_all_axes_quiet_continuously(live, bad):
    ctrl, _, _ = live
    assert ctrl.follow_joint_trajectory([PARK])
    stream = ctrl._stream
    assert not stream.settled_home(.004, MEASURED, 0., .01)
    stream.phase = stream.path.duration

    def sample(q=MEASURED, v=0., dt=.004, tolerance=.01):
        stream.elapsed += dt
        return stream.settled_home(dt, q, v, tolerance)

    for _ in range(50):
        assert not sample()
    assert .19 < stream.dwell < HOME_DWELL
    q = MEASURED.copy()
    if bad == "joint":
        q[5] = -.010001
    if bad == "nan":
        q[1] = np.nan
    assert not sample(q, ARRIVAL_SPEED + 1.e-6 if bad == "speed" else 0.,
                      .009 if bad == "gap" else .004, .008 if bad == "tighter" else .01)
    assert stream.dwell == 0.
    for _ in range(48):
        assert not sample()
    assert any(sample() for _ in range(5))


@pytest.mark.parametrize("bad", ["speed", "position", "reference"])
def test_final_feedback_rechecked_after_writer_ack(live, monkeypatch, bad):
    ctrl, _, _ = live
    wait = ctrl.wait_until_idle

    def changed(timeout):
        assert wait(timeout)
        if bad == "speed":
            ctrl._arrival_v[2] = .026
        elif bad == "position":
            ctrl._last_q[2] = .0105
        else:
            ctrl._q_target[0] += .0001
        return True

    monkeypatch.setattr(ctrl, "wait_until_idle", changed)
    with pytest.raises(HomeUnconfirmed, match="latest feedback"):
        ctrl.return_for_operator()
    assert not ctrl.home_confirmed and ctrl.home_attempts == 1


def test_cancel_drops_pending_path_only_after_verified_hold(live, monkeypatch):
    ctrl, arm, state = live
    ctrl._reset(EDGE_REF)
    ctrl._takeover = False
    ctrl._last_q = state.q = EDGE_Q.copy()
    assert ctrl.follow_joint_trajectory([EDGE_REF + .001])
    assert ctrl.follow_joint_trajectory([EDGE_REF + .002])
    assert ctrl._stream.pending is not None
    ctrl._trim._trim[:] = .1
    ctrl.hold_for_operator()
    assert ctrl._stream.path is ctrl._stream.pending is None and not ctrl.is_moving()
    np.testing.assert_array_equal(ctrl._stream.ref.q, EDGE_Q)
    np.testing.assert_array_equal(ctrl._trim._trim, 0.)
    np.testing.assert_array_equal(state.writes[-2], EDGE_Q)
    assert state.writes[-1] == "gripper"
    # Examine the proposed return without executing a trajectory.
    def inspect(timeout):
        path = ctrl._stream.path
        np.testing.assert_array_equal(path.controls[0, 0], EDGE_Q)
        np.testing.assert_array_equal(path.goal, PARK)
        assert timeout == pytest.approx(path.duration + 15.)
        return False
    monkeypatch.setattr(ctrl, "wait_until_idle", inspect)
    with pytest.raises(HomeUnconfirmed, match="Homing timeout"):
        ctrl.return_for_operator()
    assert arm._running and not ctrl.home_confirmed


@pytest.mark.parametrize("fault", ["estop", "temperature", "feedback", "collision", "write", "stale"])
def test_cancel_never_retries_a_fault_or_an_unverified_hold(live, monkeypatch, fault):
    ctrl, arm, state = live
    if fault == "estop":
        arm._running = False
    elif fault == "temperature":
        monkeypatch.setattr(type(arm), "temperature_stop_reason", property(lambda _: "thermal trip"))
    elif fault == "collision":
        monkeypatch.setattr(ctrl._guard, "edge_clear", lambda *a: False)
    elif fault == "write":
        def fail(*a, **k):
            raise RuntimeError("gripper failed")
        monkeypatch.setattr(arm.gripper, "send_mit", fail)
    elif fault == "stale":
        ctrl._tick_stamp = time.perf_counter() - 1.
    else:
        state.q[2] = np.nan
    monkeypatch.setattr(console, "_retry", lambda *_: pytest.fail("must not offer recovery"))
    with pytest.raises(RuntimeError):
        console.operator_home(ctrl, cancelled=True)
    assert not ctrl.home_confirmed and ctrl.home_attempts == 0


@pytest.mark.parametrize("action", ["q", "disable", "interrupt", "healthy"])
def test_console_only_retries_on_explicit_q(live, monkeypatch, action):
    ctrl, arm, state = live
    calls = []
    park = ctrl.return_for_operator

    def home():
        calls.append("home")
        if len(calls) == 1 and action != "healthy":
            if action == "interrupt":
                raise KeyboardInterrupt
            raise HomeUnconfirmed("timeout")
        park()

    ctrl._tick_stamp = time.perf_counter()
    monkeypatch.setattr(ctrl, "return_for_operator", home)
    stream = io.StringIO("unrelated\n" + ("disable" if action == "disable" else "q") + "\n")
    monkeypatch.setattr(stream, "isatty", lambda: True)
    monkeypatch.setattr(console.sys, "stdin", stream)
    monkeypatch.setattr(console.select, "select", lambda *args: ([stream], [], []))
    previous = signal.getsignal(signal.SIGINT)
    with pytest.raises(HomeUnconfirmed if action == "disable" else KeyboardInterrupt):
        console.operator_home(ctrl, cancelled=True)
    assert signal.getsignal(signal.SIGINT) == previous
    assert ctrl.home_confirmed == (action != "disable")
    assert len(calls) == (1 if action in ("disable", "healthy") else 2)
    assert state.writes[-1] == "gripper" and arm._running


@pytest.mark.parametrize("scenario", ["cancel", "cancel_preview", "no_home", "fault", "rejected_preview", "normal"])
def test_drawing_runner_records_home_separately_from_task_result(live, monkeypatch, tmp_path, scenario):
    ctrl, arm, state = live
    args = drawing.options("rectangle", ["--arm", "rs", "--policyik-full"])
    args.real = True
    args.home = scenario != "no_home"
    args.log_csv = tmp_path / "test.csv"
    monkeypatch.setattr(ctrl, "start", lambda: None)
    monkeypatch.setattr(arm, "disconnect", lambda: state.writes.append("disconnect"))

    def preview(*a, **kw):
        if scenario == "cancel_preview":
            raise KeyboardInterrupt
        if scenario == "rejected_preview":
            raise ValueError("planning failed")
        return .08

    def draw(controller, steps, cycle, timeout):
        controller.recorder.step = steps[1]
        if scenario == "fault":
            raise RuntimeError("read failed")
        if scenario != "normal":
            raise KeyboardInterrupt

    monkeypatch.setattr(ctrl, "preview", preview)
    monkeypatch.setattr(drawing, "run_cycle", draw)
    error = None
    with args.log_csv.open("x", newline="") as file:
        try:
            drawing.execute(ctrl, args, drawing.rectangle_steps, None, file)
        except (KeyboardInterrupt, ValueError, RuntimeError) as exc:
            error = exc
    drawing.save_status(ctrl, args, error)
    status = json.loads(args.log_csv.with_suffix(".status.json").read_text())
    assert state.writes[-1] == "disconnect"
    assert sum(isinstance(w, str) and w == "disconnect" for w in state.writes) == 1
    if scenario in ("cancel", "cancel_preview", "normal"):
        assert status["home_confirmed"] is True and status["home_attempts"] == 1
        assert status["step"] == "HOME" and state.writes[-2] == "gripper"
        with args.log_csv.open() as f:
            rows = list(csv.DictReader(f))
        assert any(r["step"] == "HOME" for r in rows)
        assert float(rows[-1]["arrival_dwell_s"]) >= HOME_DWELL
    else:
        assert not status["home_confirmed"] and status["home_attempts"] == 0
        assert state.writes == ["disconnect"]
    if scenario == "cancel_preview":
        assert status["result"] == "interrupted" and status["cancelled_step"] == "HOLD"
    elif scenario in ("cancel", "no_home"):
        assert status["result"] == "interrupted" and status["cancelled_step"] == "FRONT_E1"
    else:
        assert status["result"] == ("completed" if scenario == "normal" else "error")


def test_second_interrupt_is_deferred_through_disconnect(monkeypatch):
    events = []
    previous = signal.getsignal(signal.SIGINT)

    def end(*, home):
        assert not home
        events.append("start")
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        events.append("done")

    with pytest.raises(KeyboardInterrupt):
        console.disconnect(SimpleNamespace(end=end))
    assert signal.getsignal(signal.SIGINT) == previous and events == ["start", "done"]
