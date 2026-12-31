"""Recorded encoder samples and packet capture for examples 9 and 10."""
from importlib import import_module
import io
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from reBotArm_control_py.actuator import RebotArm
from reBotArm_control_py.calibration.profile import MITProfile
from reBotArm_control_py.controllers import RebotArmEndPose
from reBotArm_control_py.controllers.b601 import StopBlend
from reBotArm_control_py.controllers.guided_home import GuidedHome, HOME_SPEED, HOME_TOLERANCE
from reBotArm_control_py.controllers.hand_guiding import GuideSupport, PolicyIKHandGuiding
from reBotArm_control_py.controllers.measured_motion import HomeUnconfirmed

cli = import_module("example.9_gravity_compensation")
locked_cli = import_module("example.10_gravity_compensation_lock")
MODEL = Path(__file__).resolve().parents[1] / "urdf/RS/identified/ReBot_Arm_RS_121.urdf"
# Last measured HOLD and a mid-edge sample in local case 15 records.
Q = np.array([-6., 18., 26., 7., -1., -4.]) * (2. * np.pi / 16384.)
MID = np.array([-.004601942, 2.014178276, 1.754161, -1.310442805, -.00076699, -.002300971])


@pytest.fixture
def capture(monkeypatch, tmp_path, request):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected hardware access")

    for name in ("connect", "_make_controller", "start_control_loop", "disconnect", "get_state"):
        monkeypatch.setattr(RebotArm, name, forbidden)
    monkeypatch.setattr(cli, "LOG_DIR", tmp_path / "guide9")
    monkeypatch.setattr(locked_cli, "LOG_DIR", tmp_path / "guide10")

    robot = RebotArm("rebotarm_rs.yaml", rate=250.)
    base = RebotArmEndPose(robot, identified_urdf=MODEL)
    profile = MITProfile.current(base).edit(0, kp=160., kd=15.5).edit(3, kd=6.2)
    path = tmp_path / "tuned.mit.yaml"
    path.write_bytes(profile.encode())
    controller = getattr(request, "param", PolicyIKHandGuiding)
    ctrl = controller(robot, identified_urdf=MODEL, mit_profile=path)
    ctrl._prepare_geometry()
    ctrl._reset(Q)
    ctrl._start_blend = StopBlend(Q, Q, ctrl._limits)
    ctrl._running = ctrl._loop_started = robot._running = True
    robot._ctrl_thread = threading.current_thread()
    ctrl.set_gripper_target(.04)
    state = SimpleNamespace(q=Q.copy(), v=np.zeros(6), arm=[], gripper=[])
    monkeypatch.setattr(ctrl, "start", lambda: None)
    def read_arm(**kw):
        if ctrl._home_run is not None:
            for name in robot.arm.joint_names:
                robot.arm._motion_frames[name] = (len(state.arm), time.monotonic())
        return state.q.copy(), state.v.copy()

    monkeypatch.setattr(robot.arm, "read_motion_feedback", read_arm)
    monkeypatch.setattr(robot.gripper, "read_motion_feedback", lambda **kw: (np.array([.04]), np.zeros(1)))
    monkeypatch.setattr(robot.arm, "send_mit", lambda q, **kw: state.arm.append(dict(q=q.copy(), **kw)))
    monkeypatch.setattr(robot.gripper, "send_mit", lambda q, **kw: state.gripper.append(q.copy()))
    monkeypatch.setattr(robot, "disable_all", Mock())
    monkeypatch.setattr(ctrl._drive, "command", forbidden)
    monkeypatch.setattr(ctrl._trim, "update", forbidden)
    monkeypatch.setattr(ctrl.dynamics, "torque", forbidden)

    def tick():
        ctrl._loop_cb(robot, ctrl._period)
    monkeypatch.setattr(ctrl._changed, "wait", lambda *a, **kw: tick())
    return ctrl, state, tick


def test_rs_takeover_at_negative_j2_supports_from_first_packet(capture):
    ctrl, state, tick = capture
    state.q[1] = -.00456  # Recorded J2 reading that previously rejected startup.
    measured = ctrl._takeover_measurement(state.q)
    target = ctrl._initial_reference(measured)
    ctrl._reset_for_takeover(measured, target)
    ctrl.set_hand_guiding(True)
    assert len(state.arm) == 1
    tick()
    assert "J2" in ctrl.support_reason and not ctrl.last_error
    for packet in state.arm:
        np.testing.assert_array_equal(packet["kp"], 0.)
        np.testing.assert_allclose(packet["tau"], ctrl.dynamics.gravity(state.q))
    with pytest.raises(RuntimeError, match="J2"):
        ctrl._checked_measurement(state.q)
    state.q = Q.copy()
    tick()
    assert not ctrl.support_reason and not ctrl.last_error
    np.testing.assert_allclose(state.arm[-1]["q"], Q)
    ctrl.rebotarm.disable_all.assert_not_called()


def test_rs_takeover_still_requires_six_finite_angles(capture):
    ctrl, _, _ = capture
    for invalid in (Q[:-1], np.full(6, np.nan), np.full(6, np.inf)):
        with pytest.raises(RuntimeError, match="Invalid feedback"):
            ctrl._takeover_measurement(invalid)


def test_guide_packets_follow_measurement_and_blend(capture, monkeypatch):
    ctrl, state, tick = capture
    ctrl.set_hand_guiding(True)
    first = state.arm[-1]
    assert first["kp"][0] == 160. and first["kd"][0] == 15.5
    assert first["kd"][3] == 5.
    gravity = ctrl.dynamics.gravity
    calls = Mock(wraps=gravity)
    monkeypatch.setattr(ctrl.dynamics, "gravity", calls)
    state.q[1] += .001
    # 125 MIT frames in 0.5 seconds, 50 guide/gravity updates.
    for i in range(125):
        tick()
        if i == 59:
            u = .24 / .5
            blend = u ** 2 * (3. - 2. * u)
            packet = state.arm[-1]
            np.testing.assert_allclose(packet["q"], Q + blend * (state.q - Q))
            assert packet["kp"][0] == pytest.approx(160. + blend * (15. - 160.))
            assert packet["kd"][3] == pytest.approx(6.2 + blend * (.1 - 6.2))
    assert calls.call_count == 50
    assert len(state.arm) == len(state.gripper) == 127
    packet = state.arm[-1]
    np.testing.assert_allclose(packet["q"], state.q)
    np.testing.assert_allclose(packet["kp"], 15.)
    np.testing.assert_allclose(packet["kd"], .1)
    np.testing.assert_allclose(packet["tau"], gravity(state.q))
    np.testing.assert_array_equal(packet["vel"], np.zeros(6))
    assert packet["strict"] is True
    np.testing.assert_allclose(state.gripper, .04)
    tau = ctrl.get_gravity_torques()
    tau[:] = 0.
    np.testing.assert_allclose(ctrl.get_gravity_torques(), gravity(state.q))


@pytest.mark.parametrize("capture", [locked_cli.RSVelocityLock], indirect=True)
def test_lock_release_settle_and_recover(capture):
    ctrl, state, tick = capture
    ctrl.set_hand_guiding(True)
    assert ctrl.lock.status == "STARTUP"
    for _ in range(125):
        tick()
    assert ctrl.lock.status == "LOCKED"
    np.testing.assert_allclose(state.arm[-1]["kp"], 8.)
    np.testing.assert_allclose(state.arm[-1]["kd"], 1.)
    state.q[0] += .0003
    for _ in range(5):
        tick()
    np.testing.assert_array_equal(state.arm[-1]["q"], Q)
    assert ctrl.lock._integral[0] < 0.
    # A change in the encoder alone releases the wrist, with zero motor speed.
    state.q[5] += .005
    for _ in range(4):
        tick()
    assert ctrl.lock.status == "FOLLOW"
    np.testing.assert_array_equal(ctrl.lock._integral, 0.)
    np.testing.assert_array_equal(state.arm[-1]["q"], state.q)
    for _ in range(35):
        tick()
    assert ctrl.lock.status == "FOLLOW"
    for _ in range(50):
        tick()
    assert ctrl.lock.status == "LOCKED"
    ctrl.set_hand_guiding(False)
    state.q[0] += .001
    ctrl.set_hand_guiding(True)
    for _ in range(125):
        tick()
    np.testing.assert_array_equal(state.arm[-1]["q"], state.q)
    np.testing.assert_array_equal(ctrl.lock._integral, 0.)


@pytest.mark.parametrize("capture", [locked_cli.RSVelocityLock], indirect=True)
@pytest.mark.parametrize("ending", ["q", "Ctrl+C", "EOF"])
def test_lock_exit_uses_tuned_home_without_integral(capture, ending, monkeypatch):
    ctrl, state, tick = capture
    stream = io.StringIO()

    def stop():
        for _ in range(125):
            tick()
        state.q[0] += .0003
        for _ in range(5):
            tick()
        assert ctrl.lock._integral[0] < 0.
        if ending == "Ctrl+C":
            raise KeyboardInterrupt
        return "q\n" if ending == "q" else ""

    stream.readline = stop
    monkeypatch.setattr(locked_cli.sys, "stdin", stream)
    monkeypatch.setattr(locked_cli.select, "select", lambda *a: ([stream], [], []))
    monkeypatch.setattr(ctrl, "end", Mock())
    monkeypatch.setattr(cli.b601_guidance.b601_exit, "_retry", lambda *_: pytest.fail("unexpected retry"))
    locked_cli.run_guided(ctrl)
    assert ctrl.home_confirmed and ctrl.last_home.confirmed
    np.testing.assert_array_equal(ctrl.last_home.start, state.q)
    np.testing.assert_array_equal(state.arm[-1]["q"], 0.)
    np.testing.assert_allclose(state.arm[-1]["tau"], ctrl.dynamics.gravity(state.q), atol=1e-12)
    assert state.arm[-1]["kp"][0] == 160. and state.arm[-1]["kd"][3] == 5.
    ctrl.end.assert_called_once_with(home=False)
    report, = locked_cli.LOG_DIR.glob("*-guide10.json")
    info = json.loads(report.read_text())
    assert info["exit_command"] == ending and info["home_confirmed"] and info["home"]["zero_sent"]
    lock = info["velocity_lock"]
    assert lock["send"]["count"] > lock["update"]["count"] > 0
    assert [e["status"] for e in lock["events"]] == ["STARTUP", "LOCKED"]


def test_hold_and_resume_reanchor_to_new_feedback(capture):
    ctrl, state, tick = capture
    ctrl.set_hand_guiding(True)
    for _ in range(125):
        tick()
    state.q[0] += .001
    held = state.q.copy()
    ctrl.set_hand_guiding(False)
    state.q[1] += .001
    tick()
    packet = state.arm[-1]
    np.testing.assert_array_equal(packet["q"], held)
    np.testing.assert_allclose(packet["tau"], ctrl.dynamics.gravity(state.q))
    np.testing.assert_allclose(packet["kp"], ctrl._drive.profile.kp)
    assert packet["kd"][3] == 5.
    ctrl.set_hand_guiding(True)
    np.testing.assert_array_equal(state.arm[-1]["q"], state.q)
    assert ctrl._blend == 0.
    tick()
    previous = len(state.arm)
    ctrl.set_hand_guiding(True)
    assert len(state.arm) == previous  # repeated guide does not reengage stiffness


@pytest.mark.parametrize("problem", ["velocity", "jump"])
def test_outlier_waits_for_distinct_frame_and_resumes(capture, problem):
    ctrl, state, tick = capture
    ctrl.set_hand_guiding(True)
    frames = ctrl.rebotarm.arm._motion_frames
    frames["joint2"] = (42, 0.)
    if problem == "velocity":
        state.v[1] = 55.
    else:
        state.q[1] += .5
    for _ in range(3):
        tick()
        assert ctrl.support_reason and "J2" in ctrl.support_reason
        np.testing.assert_array_equal(state.arm[-1]["kp"], 0.)
        np.testing.assert_allclose(state.arm[-1]["tau"], ctrl.dynamics.gravity(Q))
    frames["joint2"] = (43, .012)
    state.q, state.v = Q.copy(), np.zeros(6)
    tick()
    assert not ctrl.support_reason and not ctrl.last_error
    np.testing.assert_allclose(state.arm[-1]["kp"], 15.)
    ctrl.rebotarm.disable_all.assert_not_called()


@pytest.mark.parametrize("problem", ["velocity", "jump", "timeout"])
def test_persistent_invalid_feedback_still_stops(capture, problem):
    ctrl, state, tick = capture
    ctrl.set_hand_guiding(True)
    if problem == "jump":
        state.q[1] += .7
    else:
        state.v[1] = 55.
    frames = ctrl.rebotarm.arm._motion_frames
    frames["joint2"] = (42, 0.)
    tick()
    if problem == "timeout":
        for _ in range(25):
            tick()
            if ctrl.last_error:
                break
    else:
        frames["joint2"] = (43, .004)
        tick()
    assert "复核" in ctrl.last_error
    ctrl.rebotarm.disable_all.assert_called_once()


@pytest.mark.parametrize("problem", ["joint", "contact", "reference"])
def test_manual_boundary_support_never_chases_a_limit(capture, monkeypatch, problem):
    ctrl, state, tick = capture
    ctrl.set_hand_guiding(True)
    with monkeypatch.context() as patch:
        if problem == "joint":
            state.q[1] = -.005
        elif problem == "contact":
            patch.setattr(ctrl._guard, "contact", lambda _: ("gripper", "link2"))
        else:
            patch.setattr(ctrl._guard, "edge_clear", lambda *_: False)
        for _ in range(8):
            tick()
        assert ctrl.support_reason and not ctrl.last_error
        with pytest.raises(GuideSupport):
            ctrl.set_hand_guiding(False)
        np.testing.assert_allclose(state.arm[-1]["tau"], ctrl.dynamics.gravity(state.q))
        np.testing.assert_array_equal(state.arm[-1]["kp"], 0.)
        np.testing.assert_array_equal(state.arm[-1]["vel"], 0.)
        assert np.all(state.arm[-1]["kd"] > 0.)
        assert not ctrl.home_attempts and not ctrl._hold_requested
    state.q = Q + .001
    tick()
    assert not ctrl.support_reason and not ctrl.last_error
    np.testing.assert_allclose(state.arm[-1]["q"], state.q)
    np.testing.assert_allclose(state.arm[-1]["kp"], 15.)
    ctrl.rebotarm.disable_all.assert_not_called()


def test_request_during_support_cannot_be_accepted_by_next_safe_frame(capture):
    ctrl, state, tick = capture
    ctrl.set_hand_guiding(True)
    state.q[1] = -.005
    tick()
    state.q = Q.copy()
    with pytest.raises(GuideSupport, match="J2"):
        ctrl.hold_for_operator()
    tick()
    assert not ctrl._hold_requested and ctrl._guide_origin is not None
    assert not ctrl.home_attempts
    np.testing.assert_allclose(state.arm[-1]["kp"], ctrl.GUIDE_KP)


def test_no_stale_pose_reused_while_waiting_for_outlier(capture):
    ctrl, state, tick = capture
    ctrl.set_hand_guiding(True)
    ctrl._previous_age = np.full(6, .099)
    before = len(state.arm)
    state.v[1] = 55.
    tick()
    assert "复核超时" in ctrl.last_error
    assert len(state.arm) == before
    ctrl.rebotarm.disable_all.assert_called_once()


@pytest.mark.parametrize("problem", ["joint", "contact", "velocity"])
def test_automatic_playback_remains_strict(capture, monkeypatch, problem):
    ctrl, state, tick = capture
    ctrl.set_hand_guiding(True)
    ctrl.set_hand_guiding(False)
    if problem == "joint":
        state.q[1] = -.005
    elif problem == "contact":
        state.q[1] += .001
        monkeypatch.setattr(ctrl._guard, "contact", lambda _: ("gripper", "link2"))
    else:
        state.v[1] = 55.
    tick()
    assert ctrl.last_error and not ctrl.home_confirmed
    ctrl.rebotarm.disable_all.assert_called_once()


@pytest.mark.parametrize("fault", ["feedback", "collision", "temperature", "write", "stopped"])
def test_unverified_hold_never_starts_home(capture, monkeypatch, fault):
    ctrl, state, tick = capture
    robot = ctrl.rebotarm

    def fail(_):
        ctrl.set_hand_guiding(True)
        if fault == "temperature":
            monkeypatch.setattr(RebotArm, "temperature_stop_reason", property(lambda _: "thermal"))
        elif fault == "feedback":
            state.q[1] = np.nan
        elif fault == "collision":
            monkeypatch.setattr(ctrl._guard, "edge_clear", lambda *a: False)
        elif fault == "write":
            monkeypatch.setattr(robot.gripper, "send_mit", Mock(side_effect=RuntimeError("gripper")))
        else:
            robot._running = False

    monkeypatch.setattr(cli, "interact", fail)
    def leave(controller, *, support):
        assert fault == "collision" and support and controller.support_reason
        raise RuntimeError("manual disable")
    monkeypatch.setattr(cli.b601_guidance.b601_exit, "_retry", leave)
    end = Mock()
    monkeypatch.setattr(ctrl, "end", end)
    with pytest.raises(RuntimeError):
        cli.run_guided(ctrl)
    assert not ctrl.home_confirmed and ctrl.home_attempts == 0
    end.assert_called_once_with(home=False)
    report, = cli.LOG_DIR.glob("*-guide9.json")
    summary = json.loads(report.read_text())
    assert summary["error"] and not summary["home_confirmed"]


@pytest.mark.parametrize("ending", ["q", "quit", "exit", "eof", "interrupt"])
def test_console_reports_torque_holds_then_confirms_home(capture, monkeypatch, capsys, ending):
    ctrl, state, tick = capture
    stream = io.StringIO("tau\nhold\nguide\n" + (ending if ending != "eof" else ""))
    if ending == "interrupt":
        stream.readline = Mock(side_effect=["tau\n", "hold\n", "guide\n", KeyboardInterrupt])
    monkeypatch.setattr(cli.sys, "stdin", stream)
    monkeypatch.setattr(cli.select, "select", lambda *args: ([stream], [], []))
    monkeypatch.setattr(ctrl, "end", Mock())
    monkeypatch.setattr(cli.b601_guidance.b601_exit, "_retry", lambda *_: pytest.fail("unexpected recovery"))
    cli.run_guided(ctrl)
    text = capsys.readouterr().out
    assert "重力前馈" in text and "按实测姿态保持" in text and "六轴回零已确认" in text
    assert ctrl.home_confirmed and ctrl.home_attempts == 1
    ctrl.end.assert_called_once_with(home=False)
    assert all(not packet["vel"].any() for packet in state.arm)
    report, = cli.LOG_DIR.glob("*-guide9.json")
    summary = json.loads(report.read_text())
    assert summary["home_confirmed"] and summary["error"] is None
    assert summary["exit_command"] == {"interrupt": "Ctrl+C", "eof": "EOF"}.get(ending, ending)


@pytest.mark.parametrize("interrupt", [True, False])
def test_no_automatic_home_after_boundary_support(capture, monkeypatch, interrupt):
    ctrl, state, tick = capture
    def commands(controller):
        controller.set_hand_guiding(True)
        state.q[1] = -.020  # Outside the explicit ±1° return window.
        tick()
        if interrupt:
            raise KeyboardInterrupt
        return "q"

    def retry(controller, *, support):
        assert support and not controller.home_attempts
        assert "J2" in controller.support_reason
        state.q = Q.copy()
        for _ in range(5):
            tick()
        assert not controller.home_attempts and not controller.support_reason
        assert not controller._hold_requested
        assert controller._guide_origin is not None
        # Return from the recovery menu corresponds to an explicit q.

    monkeypatch.setattr(cli, "interact", commands)
    monkeypatch.setattr(ctrl, "end", Mock())
    monkeypatch.setattr(cli.b601_guidance.b601_exit, "_retry", retry)
    cli.run_guided(ctrl)
    assert ctrl.home_attempts == 1 and ctrl.home_confirmed
    report, = cli.LOG_DIR.glob("*-guide9.json")
    summary = json.loads(report.read_text())
    assert "J2" in summary["guide_events"][0]["reason"]
    assert summary["guide_events"][-1]["reason"] == "恢复拖动"


def test_exit_from_hold_captures_last_encoder_sample(capture, monkeypatch):
    ctrl, state, _ = capture

    def commands(controller):
        controller.set_hand_guiding(True)
        controller.set_hand_guiding(False)
        state.q[1] += 2. * np.pi / 16384.

    monkeypatch.setattr(cli, "interact", commands)
    monkeypatch.setattr(ctrl, "end", Mock())
    monkeypatch.setattr(cli.b601_guidance.b601_exit, "_retry", lambda *_: pytest.fail("unexpected recovery"))
    cli.run_guided(ctrl)
    assert ctrl.home_confirmed
    np.testing.assert_array_equal(ctrl.last_home.start, state.q)
    np.testing.assert_array_equal(state.arm[-1]["q"], np.zeros(6))


def test_home_is_direct_quintic_with_policyik_speed(capture, monkeypatch):
    ctrl, state, _ = capture
    monkeypatch.setattr(ctrl._planner.checker, "route", lambda *args: pytest.fail("no automatic detour"))
    monkeypatch.setattr(ctrl._planner.checker, "edge_clear", lambda *args: pytest.fail("whole path preflight"))
    ctrl.set_hand_guiding(True)
    # Final J3 in the 10:18:07 guide9 log was 0.703125 degrees.
    state.q[1:3] = [.00882038939744234, .012271846644580364]
    ctrl.hold_for_return()
    ctrl.return_for_operator()
    assert ctrl.home_confirmed and ctrl.last_home.confirmed
    np.testing.assert_array_equal(state.arm[-1]["q"], np.zeros(6))
    np.testing.assert_allclose(state.arm[-1]["tau"], ctrl.dynamics.gravity(state.q))
    assert state.arm[-1]["kp"][0] == 160. and state.arm[-1]["kd"][3] == 5.
    assert not ctrl.last_error


def test_explicit_return_can_accept_negative_j2_at_the_fold(capture):
    ctrl, state, tick = capture
    ctrl.set_hand_guiding(True)
    state.q[1] = -.00456
    tick()
    assert "J2" in ctrl.support_reason
    ctrl.hold_for_return()
    ctrl.return_for_operator()
    assert ctrl.home_confirmed
    np.testing.assert_array_equal(state.arm[-1]["q"], 0.)


def test_return_waits_for_last_axis_to_refresh_after_zero(capture, monkeypatch):
    ctrl, state, _ = capture
    ctrl.set_hand_guiding(True)
    ctrl.hold_for_return()
    arm = ctrl.rebotarm.arm
    read = arm.read_motion_feedback
    after_zero = []

    def keep_one_old_frame(**kwargs):
        result = read(**kwargs)
        plan = ctrl.last_home
        if plan is not None and plan.zero_sent is not None:
            after_zero.append(len(state.arm))
            if len(after_zero) == 1:
                arm._motion_frames["joint3"] = (0, plan.zero_sent - .001)
        return result

    monkeypatch.setattr(arm, "read_motion_feedback", keep_one_old_frame)
    ctrl.return_for_operator()
    assert ctrl.home_confirmed and len(after_zero) == 2


def test_guided_home_time_law_and_common_tracking_pace():
    plan = GuidedHome(MID)
    assert plan.duration == pytest.approx(2 * max(abs(MID)) / HOME_SPEED)
    assert GuidedHome(Q).duration == pytest.approx(np.sqrt(5.773502691896258 * max(abs(Q)) / 1.4))
    while plan.phase < plan.duration:
        previous = plan.reference.copy()
        value = plan.advance(plan.period, previous)
        u = plan.phase / plan.duration
        np.testing.assert_allclose(value, MID * (1 - 10*u**3 + 15*u**4 - 6*u**5), atol=1.e-13)
        assert max(abs(value - previous)) <= HOME_SPEED * plan.period
    np.testing.assert_array_equal(plan.reference, 0.)
    stalled = GuidedHome(MID)
    behind = MID.copy()
    behind[1] += .05
    np.testing.assert_array_equal(stalled.advance(.004, behind), MID)
    assert stalled.phase == 0.


@pytest.mark.parametrize("axis", range(6))
@pytest.mark.parametrize("sign", [-1, 1])
def test_all_six_axes_require_fresh_feedback_at_inclusive_one_degree(axis, sign):
    q = np.zeros(6)
    plan = GuidedHome(q)
    while plan.phase < plan.duration:
        plan.advance(.004, q)
    plan.written(1., q, np.full(6, .999))
    plan.written(1.01, q, np.full(6, .999))
    assert not plan.finished
    q[axis] = sign * (HOME_TOLERANCE + 1.e-8)
    plan.written(1.02, q, np.full(6, 1.015))
    assert not plan.finished
    q[axis] = sign * np.deg2rad(1.)
    plan.written(1.03, q, np.full(6, 1.025))
    assert plan.confirmed and plan.issue is None


def test_guided_home_never_confirms_from_reference_alone():
    q = np.zeros(6)
    plan = GuidedHome(q)
    while plan.phase < plan.duration:
        plan.advance(.004, q)
    plan.written(0., q, np.full(6, -.01))
    q[2] = np.deg2rad(1.1)
    plan.written(.5, q, np.full(6, .49))
    assert not plan.confirmed and "J3" in plan.issue


@pytest.mark.parametrize("axis", range(6))
@pytest.mark.parametrize("stamp,accepted", [(10., False), (10.5, True), (10.500001, False)])
def test_guided_home_checks_both_time_boundaries_on_every_axis(axis, stamp, accepted):
    q = np.zeros(6)
    plan = GuidedHome(q)
    while plan.phase < plan.duration:
        plan.advance(.004, q)
    plan.written(10., q, np.full(6, 9.999))
    times = np.full(6, 10.499)
    times[axis] = stamp
    # Processing may finish just after the deadline. Use the actual acquisition times.
    plan.written(10.502, q, times)
    assert plan.finished and plan.confirmed is accepted
    assert (plan.issue is None) is accepted
    assert plan.report()["feedback_window_s"] == pytest.approx((min(times) - 10., max(times) - 10.))


def test_guided_home_rejects_a_single_late_axis_even_with_five_fresh_encoders(capture, monkeypatch):
    ctrl, state, _ = capture
    ctrl.set_hand_guiding(True)
    ctrl.hold_for_return()
    arm = ctrl.rebotarm.arm
    read = arm.read_motion_feedback

    def late_axis(**kwargs):
        feedback = read(**kwargs)
        plan = ctrl.last_home
        if plan is not None and plan.zero_sent is not None:
            plan.zero_sent = time.monotonic() - .501
            for name in arm.joint_names:
                arm._motion_frames[name] = (len(state.arm), plan.zero_sent + .499)
            arm._motion_frames["joint4"] = (len(state.arm), plan.zero_sent + .501)
        return feedback

    monkeypatch.setattr(arm, "read_motion_feedback", late_axis)
    with pytest.raises(HomeUnconfirmed, match="反馈超出"):
        ctrl.return_for_operator()
    assert not ctrl.home_confirmed


def test_guided_home_blocks_only_the_next_step_and_preserves_last_reference():
    guard = Mock()
    guard.step_contact.side_effect = [None, ("link2", "link5")]
    plan = GuidedHome(MID, guard=guard)
    first = plan.advance(.004, MID).copy()
    assert not np.array_equal(first, MID)
    assert all(not np.array_equal(call.args[2], np.zeros(6)) for call in guard.step_contact.call_args_list)
    phase = plan.phase
    np.testing.assert_array_equal(plan.advance(.004, first), first)
    assert "link2 / link5" in plan.issue and not plan.confirmed and plan.phase == phase
    assert plan.zero_sent is None


def test_blocked_home_step_immediately_holds_measured_pose(capture, monkeypatch):
    ctrl, state, _ = capture
    ctrl.set_hand_guiding(True)
    ctrl.hold_for_return()
    initial = len(state.arm)
    check = ctrl._guard.step_contact

    def block_second_step(measured, previous, target):
        if len(state.arm) == initial + 1 and not np.array_equal(target, state.q):
            return ("link2", "link5")
        return check(measured, previous, target)

    monkeypatch.setattr(ctrl._guard, "step_contact", block_second_step)
    with pytest.raises(HomeUnconfirmed, match="下一步"):
        ctrl.return_for_operator()
    assert len(state.arm) == initial + 2 and not ctrl.home_confirmed
    assert not np.array_equal(state.arm[-2]["q"], state.q)
    np.testing.assert_array_equal(state.arm[-1]["q"], state.q)
    assert ctrl.last_home.writes == 1 and not ctrl.last_error


def test_return_reports_measured_write_rate_separately_from_nominal_rate():
    q = np.zeros(6)
    plan = GuidedHome(q)
    assert plan.report()["mean_send_hz"] is None
    plan.written(0., q, np.full(6, -.01))
    plan.written(.006, q, np.full(6, -.01))
    plan.written(.010, q, np.full(6, .009))
    stats = plan.report()
    assert stats["writes"] == 3
    assert stats["rate_hz"] == 250. and stats["mean_send_hz"] == 200.
    assert not stats["confirmed"] and not stats["zero_sent"]
