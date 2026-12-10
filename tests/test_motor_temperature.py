import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from reBotArm_control_py.actuator import RebotArm
from reBotArm_control_py.actuator.temperature import TemperatureLimits


@pytest.fixture(params=["rs", "dm"])
def rig(request):
    vendor = request.param
    arm = RebotArm(f"rebotarm_{vendor}.yaml")
    protection = arm._protection
    motors = []
    for j in arm._all_joints:
        state = SimpleNamespace(pos=.08, t_mos=30., t_rotor=30., status_code=0, arbitration_id=0)
        motor = Mock()
        motor.get_state_snapshot.return_value = SimpleNamespace(state=state, feedback_age_s=.001)
        motor.robstride_get_param_i8.return_value = 0
        motor.get_register_u32.return_value = 1
        motor.robstride_get_param_f32_host_id.side_effect = lambda *args, st=state: st.pos
        motor.enable.side_effect = lambda st=state: setattr(st, "status_code", 2 if vendor == "rs" else 1)
        motor.disable.side_effect = lambda st=state: setattr(st, "status_code", 0)
        motor.send_mit.side_effect = lambda target, *args, st=state: setattr(st, "pos", target)
        motors.append(motor)
    bus = Mock()
    bus.add_robstride_motor.side_effect = motors
    bus.add_damiao_motor.side_effect = motors
    with patch.object(arm, "_make_controller", return_value=bus):
        arm.connect()
        yield arm, protection, motors, vendor
        arm.disconnect()


def wait_until(condition):
    deadline = time.monotonic() + 3
    while not condition():
        assert time.monotonic() < deadline, "Temperature monitor did not respond"
        time.sleep(.005)


def test_alarms_return_and_latch(rig, caplog):
    arm, protection, motors, vendor = rig
    arm.arm.enable(strict=True)
    arm.gripper.enable(strict=True)
    arm.start_control_loop(lambda robot, dt: None)
    state = motors[-1].get_state_snapshot.return_value.state
    sensor = "t_rotor" if vendor == "dm" else "t_mos"
    if vendor == "rs":
        state.t_rotor = 200.  # This channel is unused on RS.
    with protection.lock:
        setattr(state, sensor, 109.9)
        protection._check(protection._states(False))
        assert not caplog.records
        setattr(state, sensor, 110.)
        protection._check(protection._states(False))
        protection._check(protection._states(False))
        assert len(caplog.records) == 1
        arm.gripper.send_vel([0.])
        setattr(state, sensor, 125.)
    wait_until(lambda: bool(protection.returning))
    wait_until(lambda: not arm.control_loop_active)
    for command in (lambda: arm.arm.send_mit([0.] * 6), lambda: arm.gripper.send_pos_vel([0.]),
                    lambda: arm.arm.send_vel([0.] * 6), arm.enable_all, arm.gripper.mode_vel):
        with pytest.raises(RuntimeError, match="温度保护回零"):
            command()
    with protection.lock:
        # Advance the trajectory to its last sample; the mock follows commands.
        protection.started -= protection.duration
    wait_until(protection.home_done.is_set)
    for motor in motors:
        assert motor.send_mit.call_args.args[0] == pytest.approx(0.)
        motor.disable.assert_called_once()
    setattr(state, sensor, 30.)
    with pytest.raises(RuntimeError):
        arm.enable_joint("joint1")


def test_emergency_preempts_homing_even_with_failed_disable(rig):
    arm, protection, motors, _ = rig
    arm.enable_joint("joint1")
    state = motors[0].get_state_snapshot.return_value.state
    state.t_mos = 125.
    wait_until(lambda: motors[0].send_mit.called)
    with protection.lock:
        motors[1].disable.side_effect = [OSError("CAN"), None]
        state.t_mos = 140.
        count = motors[0].send_mit.call_count
    wait_until(lambda: "紧急失能" in (arm.temperature_stop_reason or ""))
    wait_until(lambda: motors[1].disable.call_count == 2)
    assert motors[0].send_mit.call_count == count
    assert all(m.disable.called for m in motors)
    assert all(not m.send_mit.called for m in motors[1:])


def test_hot_before_enable_and_reconnect(rig):
    arm, protection, motors, vendor = rig
    assert all(m.robstride_set_active_report.called == (vendor == "rs") for m in motors)
    motors[0].get_state_snapshot.return_value.state.t_mos = 140.
    with pytest.raises(RuntimeError, match="140.0"):
        arm.arm.enable(strict=True)
    assert all(not m.enable.called and not m.send_mit.called for m in motors)
    bus = Mock()
    bus.add_damiao_motor.side_effect = motors
    bus.add_robstride_motor.side_effect = motors
    with patch.object(arm, "_make_controller", return_value=bus):
        arm.reconnect(init_delay=0, post_setup_delay=0)
    with pytest.raises(RuntimeError, match="140.0"):
        arm.enable_joint("joint1")
    assert protection.thread.is_alive()


def test_loss_of_feedback_during_return_disables(rig):
    arm, protection, motors, _ = rig
    arm.enable_joint("joint1")
    snap = motors[0].get_state_snapshot.return_value
    snap.state.t_mos = 126.
    wait_until(lambda: motors[0].send_mit.called)
    snap.feedback_age_s = 2.
    wait_until(protection.home_done.is_set)
    assert "缺少新鲜温度反馈" in arm.temperature_stop_reason
    assert all(m.disable.called for m in motors)


def test_config_threshold_validation():
    for values in [(125, 110, 140), (110, 125, float("nan")), (110, 140, 140)]:
        with pytest.raises(ValueError):
            TemperatureLimits(*values)


@pytest.mark.parametrize("mode", ["position", "velocity"])
def test_return_preserves_operating_mode(rig, mode):
    arm, protection, motors, vendor = rig
    motor = motors[0]
    arm.enable_joint("joint1")
    if vendor == "rs":
        motor.robstride_get_param_i8.return_value = 1 if mode == "position" else 2
    else:
        motor.get_register_u32.return_value = 2 if mode == "position" else 3
    state = motor.get_state_snapshot.return_value.state
    state.t_mos = 125.
    send = (motor.send_vel if mode == "velocity" else
            motor.robstride_write_param_f32 if vendor == "rs" else motor.send_pos_vel)
    wait_until(lambda: send.called)
    motor.ensure_mode.assert_not_called()
    assert motor.enable.call_count == 1
    motor.send_mit.assert_not_called()
    arm.estop()
    assert protection.home_done.is_set()
    assert all(m.disable.called for m in motors)


def test_hardware_overtemperature_fault_takes_priority(rig):
    arm, protection, motors, vendor = rig
    arm.enable_joint("joint1")
    state = motors[0].get_state_snapshot.return_value.state
    if vendor == "rs":
        state.arbitration_id |= 1 << 18
    else:
        state.status_code = 0x0C
    wait_until(lambda: protection.reason and "硬件过温故障" in protection.reason)
    wait_until(lambda: all(m.disable.called for m in motors))
    motors[0].send_mit.assert_not_called()
