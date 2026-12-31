"""RS drawing feedback and torque arithmetic. No plant, bus or control thread."""
import csv
import io

import numpy as np
import pytest

from example.b601_drawing import DrawingController, Recorder
from reBotArm_control_py.actuator import RebotArm
from reBotArm_control_py.controllers import RebotArmEndPose
from reBotArm_control_py.controllers.b601 import StopBlend
from reBotArm_control_py.controllers.hold_trim import HoldTrim, RSBaseTrim
from reBotArm_control_py.dynamics.motion import Compensation


ZERO = np.zeros(6)
KP = np.array([50., 150., 150., 50., 50., 50.])
LIMITS = np.array([36., 36., 36., 14., 14., 14.])
TOL = np.deg2rad(.2)
DT = .004


def test_feedback_hold_is_local_to_rs_mit_drawings():
    rs, dm = RebotArm("rebotarm_rs.yaml"), RebotArm("rebotarm_dm.yaml")
    assert DrawingController(rs)._trim.feedback_hold
    assert not RebotArmEndPose(rs)._trim.feedback_hold
    assert not DrawingController(dm, arm_control_mode="mit")._trim.feedback_hold
    assert not DrawingController(rs, arm_control_mode="posvel")._trim.feedback_hold
    assert not DrawingController(rs, use_gravity_ff=False)._trim.feedback_hold
    disabled = DrawingController(rs, compensation=Compensation(hold_integral_rate=0.))
    assert not disabled._trim.feedback_hold and disabled._trim.frozen


def test_base_damping_follows_model_inertia_and_accounts_for_drive_kd():
    ctrl = DrawingController(RebotArm("rebotarm_rs.yaml", rate=250.))
    model, base = ctrl.dynamics, ctrl._trim.base
    near = np.zeros(6)
    far = np.deg2rad([-12.52881, 117.77795, 103.89299, -76.11503, 0., -12.52881])
    gravity = model.gravity(near).copy()
    base.set_damping(model.base_inertia(near), 50., 3.)
    initial = base.gain
    mass = model.base_inertia(far)
    base.set_damping(mass, 50., 3.)
    assert 0. < initial < base.gain
    assert base.gain == pytest.approx(2. * np.sqrt(50. * mass) - 3.)
    base.set_damping(mass, 50., 20.)
    assert base.gain == 0.
    np.testing.assert_allclose(model.gravity(near), gravity, atol=1e-12)
    with pytest.raises(ValueError):
        model.base_inertia([np.nan]*6)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_j1_load_is_unwound_before_crossing_and_braked_in_both_directions(sign):
    trim = HoldTrim(Compensation(), LIMITS, True, "rs", feedback_hold=True)
    trim.base.set_damping(.4151, 50., 3.)
    # Rounded samples of reference minus encoder from BASE_START, 0–0.6 s,
    # plus its mirror. No predicted response is fed back to the controller.
    trace = np.deg2rad([.611, .611, .611, .567, .457, .304, .018]) * sign
    times = np.arange(0., .6001, DT)
    results = []
    for offset in np.interp(times, np.arange(len(trace)) * .1, trace):
        error = ZERO.copy()
        error[0] = offset
        trim.observe_arrival(0., error, TOL)
        value = trim.update(DT, True, error, ZERO, KP, ZERO, ZERO, .7)
        results.append([trim._trim[0], trim.base.damping, value[0]])
        np.testing.assert_array_equal(value[1:], ZERO[1:])
    integral, brake, total = np.array(results).T * sign
    assert integral.max() > integral[-1] > 0.
    assert brake[-1] < 0. and total[-1] < 0.
    assert np.max(abs(brake)) <= .5
    assert np.max(abs(np.diff(total))) < .04


def test_j1_speed_gate_reversal_and_no_noise_damping():
    base = RSBaseTrim()
    base.set_damping(.4151, 50., 3.)
    for i in range(100):
        base.observe(DT, .0003835 * (i % 2), 0., True)
        assert abs(base.damping) < .001
    assert base.change(DT, False, .02, 0., .4, 50., 1.) == 0.
    assert base.change(DT, False, .001, .2, 0., 50., 1.) == 0.
    assert base.change(DT, False, .01, .2, 0., 50., 1.) > 0.
    assert base.change(DT, False, 0., -.2, .4, 50., 1.) < base.change(DT, False, 0., .2, .4, 50., 1.)
    assert -.04 < base.change(DT, False, .01, -.2, 1., 50., 1.) < 0.
    assert base.change(DT, False, .02, .2, .6, 50., 1.) <= 0.


@pytest.mark.parametrize("sign", [-1., 1.])
def test_j1_brake_counts_towards_anti_windup(sign):
    def correction(initial_error):
        trim = HoldTrim(Compensation(), LIMITS, True, "rs", feedback_hold=True)
        trim.base.set_damping(.4151, 50., 3.)
        error, feedforward = ZERO.copy(), ZERO.copy()
        feedforward[0] = sign * (LIMITS[0] - .01)
        for tick in range(35):
            error[0] = sign * (initial_error + .024 * tick * DT)
            trim.observe_arrival(0., error, TOL)
            trim.update(DT, True, error, ZERO, KP, feedforward, ZERO, .7)
        assert sign * trim.base.damping > .01
        return sign * trim._trim[0]

    # Same brake demand and speed, errors on opposite sides of the target.
    assert correction(.008) == 0.
    assert correction(-.008) < 0.


def test_late_axis_does_not_wind_up_the_other_five_or_push_saturated_torque():
    trim = HoldTrim(Compensation(), LIMITS, True, "rs", feedback_hold=True)
    # Recorded stationary BASE_START offsets. Only the first joint is late.
    error = np.deg2rad([.655, -.05, -.008, -.10, -.003, -.027])
    trim.observe_arrival(0., error, TOL)
    for _ in range(100):
        trim.update(DT, True, error, ZERO, KP, LIMITS, ZERO, .7)
    np.testing.assert_array_equal(trim._trim, ZERO)
    for _ in range(800):
        value = trim.update(DT, True, error, ZERO, KP, ZERO, ZERO, .7)
    assert not trim.frozen
    assert 0. < value[0] <= RSBaseTrim.HOLD_NM
    np.testing.assert_array_equal(value[1:], ZERO[1:])
    # Joint errors may be small while their combined TCP error is not.
    error[0] = 0.
    trim.observe_arrival(0., error, TOL)
    trim.update(DT, True, error, ZERO, KP, ZERO, ZERO, .7)
    assert trim._trim[3] < 0.
    trim.observe_arrival(DT, error, TOL)
    saved = trim._trim.copy()
    for _ in range(60):
        trim.update(DT, True, error, ZERO, KP, ZERO, ZERO, .7)
    np.testing.assert_array_equal(trim._trim, saved)


def test_corner_dwell_can_start_immediately_or_resume_after_a_miss(monkeypatch):
    """Exercise the actual playback/recorder with read-only feedback inputs."""
    def forbidden(*args, **kwargs):
        pytest.fail("Device access attempted")

    monkeypatch.setattr(RebotArm, "connect", forbidden)
    monkeypatch.setattr(RebotArm, "_make_controller", forbidden)
    arm = RebotArm("rebotarm_rs.yaml", rate=250.)
    ctrl = DrawingController(arm)
    ctrl._prepare_geometry()
    target = np.deg2rad([-12.52881, 117.77795, 103.89299, -76.11503, 0., -12.52881])
    measured = target.copy()
    ctrl._reset(target)
    ctrl._start_blend = StopBlend(target, target, ctrl._limits)
    ctrl._takeover = False
    ctrl._running = True
    arm.arm.motion_feedback_age = ZERO
    monkeypatch.setattr(arm.arm, "read_motion_feedback", lambda **kw: (measured.copy(), ZERO))
    monkeypatch.setattr(arm.gripper, "read_motion_feedback", lambda **kw: None)
    monkeypatch.setattr(arm.gripper, "send_mit", forbidden)
    monkeypatch.setattr(ctrl, "_stop_fault", lambda reason: pytest.fail(str(reason)))
    packets = []

    def collect(q, **fields):
        assert fields["strict"]
        np.testing.assert_array_equal(q, target)
        np.testing.assert_array_equal(fields["kp"], KP)
        np.testing.assert_array_equal(fields["kd"], arm.arm._mit_kd)
        assert np.all(abs(fields["tau"]) <= LIMITS)
        packets.append(fields["tau"].copy())

    monkeypatch.setattr(arm.arm, "send_mit", collect)
    file = io.StringIO()
    ctrl.recorder = Recorder(ctrl, None, file)
    ctrl.recorder.step = "BASE_START"

    def begin():
        assert ctrl.follow_joint_trajectory([target])
        ctrl._stream.phase = ctrl._stream.path.duration

    def ticks(n):
        for _ in range(n):
            ctrl._loop_cb(arm, DT)

    begin()
    ticks(39)
    assert ctrl._moving and ctrl._trim.frozen
    ticks(1)
    assert not ctrl._moving and ctrl._stream.dwell == pytest.approx(.16)
    begin()
    ticks(15)
    assert ctrl._stream.dwell == pytest.approx(.06)
    measured[0] -= np.deg2rad(.655)
    ticks(600)
    assert ctrl._moving and not ctrl._trim.frozen and ctrl._stream.dwell == 0.
    assert ctrl._trim._trim[0] > 0.
    measured[:] = target
    ticks(1)
    assert ctrl._moving  # crossing at speed cannot satisfy the window
    ticks(100)
    assert not ctrl._moving and ctrl._trim.frozen
    assert len(packets) == 756
    assert "到位等待" in ctrl.recorder.flush()
    rows = list(csv.DictReader(io.StringIO(file.getvalue())))
    assert rows[-1]["step"] == "HOLD"
    assert any(float(row["j1_trim_nm"]) > 0. for row in rows)
    assert any(float(row["j1_damping_nm"]) < 0. for row in rows)
    for row in rows:
        assert None not in row
        assert 0. < float(row["j1_damping_gain_nm_s_rad"]) <= 10.
        total = sum(float(row[key]) for key in ("j1_ff_nm", "j1_trim_nm", "j1_damping_nm"))
        assert float(row["j1_mit_tau_nm"]) == pytest.approx(total)
