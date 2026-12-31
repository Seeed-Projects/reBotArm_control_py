"""Exercise the real SDK packet boundary with in-memory state records."""
from dataclasses import replace
from unittest.mock import Mock, patch

from motorbridge import CallError
from motorbridge.models import MotorState, MotorStateSnapshot
import numpy as np
import pytest

from reBotArm_control_py.actuator import JointGroup, load_cfg, RebotArm


@pytest.fixture(params=("rs", "dm"))
def group(request):
    cfg = load_cfg(f"rebotarm_{request.param}.yaml")
    joint = cfg["joints"][0]
    rs = joint.vendor == "robstride"
    arb = ((joint.motor_id << 8) | joint.feedback_id) if rs else joint.feedback_id
    state = MotorState(joint.motor_id, arb, 2 if rs else 1, .2, -.1, 1.5, 21., 25.)
    drive, interface = Mock(), Mock()
    drive.get_state_snapshot.return_value = MotorStateSnapshot(state, .003, 10)
    drive.get_state.return_value = state
    g = JointGroup("arm", [joint.name], [joint], {joint.name: drive}, {joint.vendor: interface})
    return g, drive, interface


def test_motion_feedback_is_fresh_and_passive(group):
    g, drive, transport = group
    with patch("reBotArm_control_py.actuator.rebotarm.time.monotonic", return_value=10.):
        q, v = g.read_motion_feedback(.06)
    np.testing.assert_array_equal(q, [.2])
    np.testing.assert_array_equal(v, [-.1])
    np.testing.assert_allclose(g.motion_feedback_age, [.003])
    transport.poll_feedback_once.assert_called_once()
    drive.request_feedback.assert_not_called()
    drive.robstride_get_param_f32.assert_not_called()
    frame = drive.get_state_snapshot.return_value
    drive.get_state_snapshot.return_value = replace(frame, feedback_age_s=0.)
    with patch("reBotArm_control_py.actuator.rebotarm.time.monotonic", return_value=10.07):
        with pytest.raises(RuntimeError, match="repeated stale"):
            g.read_motion_feedback(.06)
    drive.get_state_snapshot.return_value = replace(frame, feedback_sequence=9)
    with pytest.raises(RuntimeError, match="backwards"):
        g.read_motion_feedback(.06)


def test_invalid_drive_state_fails_closed(group):
    g, drive, _ = group
    frame = drive.get_state_snapshot.return_value
    for change in (dict(pos=np.nan), dict(vel=np.inf), dict(status_code=0), dict(fault_code=1),
                   dict(arbitration_id=0), dict(t_mos=np.nan), dict(torq=np.nan)):
        drive.get_state_snapshot.return_value = replace(frame, state=replace(frame.state, **change))
        with pytest.raises(RuntimeError):
            g.read_motion_feedback(.06)
    for bad in (None, replace(frame, state=None), replace(frame, feedback_age_s=.08),
                replace(frame, feedback_age_s=-.001), replace(frame, feedback_sequence=-5)):
        drive.get_state_snapshot.return_value = bad
        with pytest.raises(RuntimeError):
            g.read_motion_feedback(.06)


def test_strict_send_rejects_whole_packet_and_propagates_io_failure(group):
    g, drive, _ = group
    for invalid in (np.array([]), np.zeros(2), np.array([np.nan])):
        with pytest.raises(ValueError):
            g.send_mit(invalid, strict=True)
        with pytest.raises(ValueError):
            g.send_pos_vel(invalid, strict=True)
    drive.send_mit.assert_not_called()
    drive.send_pos_vel.assert_not_called()
    drive.send_mit.side_effect = drive.send_pos_vel.side_effect = CallError("injected")
    for command in (g.send_mit, g.send_pos_vel):
        with pytest.raises(CallError):
            command(np.zeros(1), strict=True)
        command(np.zeros(1))  # backwards-compatible best-effort group API
    g.get_positions(request_feedback=False)
    drive.request_feedback.assert_not_called()


def test_missed_deadline_skips_slots_and_propagates_measured_dt():
    clock = Mock(_running=True, _ctrl_rate=500., temperature_stop_reason=None)
    actual = []

    def callback(arm, dt):
        actual.append(dt)
        if len(actual) == 2:
            arm._running = False

    clock._ctrl_fn = callback
    # The first callback took 4.5 ms. Resume at the 6 ms deadline.
    with patch("reBotArm_control_py.actuator.rebotarm.time.perf_counter",
               side_effect=[1., 1., 1.0045, 1.0045, 1.006, 1.007]), \
            patch("reBotArm_control_py.actuator.rebotarm.time.sleep") as sleep:
        RebotArm._control_loop_impl(clock)
    np.testing.assert_allclose(actual, [.002, .006])
    assert sleep.call_count == 1
    assert sleep.call_args.args[0] == pytest.approx(.0015)


def test_scheduler_disarms_on_unhandled_callback_exception():
    clock = Mock(_running=True, _ctrl_rate=500., temperature_stop_reason=None)
    clock._ctrl_fn.side_effect = ValueError("bad control output")
    with pytest.raises(ValueError):
        RebotArm._control_loop_impl(clock)
    assert not clock._running and isinstance(clock.control_loop_error, ValueError)
    clock.disable_all.assert_called_once()


def test_partial_teaching_checks_disabled_axes_and_freshness(group):
    g, drive, _ = group
    frame = drive.get_state_snapshot.return_value
    with pytest.raises(RuntimeError, match="enable state"):
        g.read_motion_feedback(.06, enabled_joints=[])
    off = replace(frame, state=replace(frame.state, status_code=0))
    drive.get_state_snapshot.return_value = off
    q, v = g.read_motion_feedback(.06, enabled_joints=[])
    np.testing.assert_allclose([q, v], [[.2], [-.1]])
    drive.get_state_snapshot.return_value = replace(off, feedback_age_s=.08)
    with pytest.raises(RuntimeError, match="stale"):
        g.read_motion_feedback(.06, enabled_joints=[])


def test_dm_startup_only_accepts_valid_fresh_frames():
    joint = load_cfg("rebotarm_dm.yaml")["joints"][0]
    state = MotorState(joint.motor_id, joint.feedback_id, 0, .2, -.1, 1.5, 21., 25.)
    frame = MotorStateSnapshot(state, .003, 10)
    drive = Mock()
    drive.get_state.return_value = state
    g = JointGroup("arm", [joint.name], [joint], {joint.name: drive}, {joint.vendor: Mock()})
    drive.get_state_snapshot.side_effect = [None, frame]
    np.testing.assert_array_equal(g.read_hold_positions(), [.2])
    drive.get_state_snapshot.side_effect = [None, replace(frame, feedback_age_s=.09)]
    np.testing.assert_array_equal(g.read_hold_positions(), [.2])
    for bad in (replace(frame, state=replace(state, arbitration_id=4)), replace(frame, feedback_age_s=.11),
                replace(frame, state=replace(state, status_code=11)), replace(frame, state=None)):
        drive.get_state_snapshot.side_effect = [None, bad]
        with pytest.raises(RuntimeError):
            g.read_hold_positions()


def test_estop_stops_scheduler_before_disarming():
    clock = Mock(_running=True)
    seen = []
    clock.disable_all.side_effect = lambda: seen.append(clock._running)
    RebotArm.estop(clock)
    assert seen == [False]
    clock.stop_control_loop.assert_called_once()
