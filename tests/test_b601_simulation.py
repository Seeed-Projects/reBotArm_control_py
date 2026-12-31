"""Exercise the SDK callback with MuJoCo in place of the packet transport."""
from unittest.mock import Mock, patch

import numpy as np
import pytest

pytest.importorskip("mujoco")

from reBotArm_control_py.actuator import load_cfg
from reBotArm_control_py.controllers import RebotArmEndPose
from reBotArm_control_py.dynamics import Compensation
from reBotArm_control_py.kinematics import load_robot_model
from reBotArm_control_py.simulation.benchmark import run_motion, safety_checks
from reBotArm_control_py.simulation.model import compare_engines
from reBotArm_control_py.simulation.plant import SimulatedArm
from reBotArm_control_py.simulation.scenarios import cases, poses, submit


PROFILES = [("rs", "mit"), ("dm", "posvel"), ("dm", "mit")]


@pytest.mark.parametrize("variant", ["rs", "dm"])
def test_engine_agreement_including_passive_fingers(variant):
    cfg = load_cfg(f"rebotarm_{variant}.yaml")
    path = cfg["urdf_path"]
    result = compare_engines(path, load_robot_model(path), cfg["end_effector_frame"])
    assert result["tcp_m"] < 1.e-11
    assert result["rotation_rad"] < 1.e-11
    assert result["gravity_nm"] < 1.e-10
    assert max(result["inertia"], result["rnea"], result["bias"]) < 1.e-6


@pytest.mark.parametrize("variant, mode", PROFILES)
def test_legacy_ik_with_real_callback_and_stable_dwell(variant, mode):
    case = cases(variant)[1]
    sim = SimulatedArm(variant, case.start, options=case.options)
    ctrl = RebotArmEndPose(sim, arm_control_mode=mode)
    ctrl.start()
    try:
        assert sim.arm.mode == mode
        sim.step()
        np.testing.assert_array_equal(sim.reference, case.start)
        assert submit(ctrl, case, poses(sim, case)[1])
        assert ctrl.is_moving() and not ctrl.wait_until_idle(0)
        old = sim.reference.copy()
        had_velocity = False
        for _ in range(2600):
            sim.step()
            assert np.max(abs(sim.reference - old)) <= .0020001
            old = sim.reference.copy()
            had_velocity |= bool(np.any(sim.ref_v))
            if not ctrl.is_moving():
                break
        assert ctrl.wait_until_idle(0) and ctrl.last_error is None
        assert had_velocity == (mode == "mit")
        if mode == "posvel":
            assert not sim.ff.any()
        assert np.max(abs(sim.data.qpos - case.goals[0])) < .002
        for _ in range(200):
            sim.step()
            np.testing.assert_array_equal(sim.reference, old)
            assert not ctrl.is_moving()
            assert not sim.ref_v.any()
    finally:
        ctrl.end(home=False)
    assert not sim.connected and not sim.arm.enabled


@pytest.mark.parametrize("variant, mode", PROFILES)
def test_reject_unsafe_target_and_fault_without_zero_jump(variant, mode):
    results = safety_checks(variant, mode)
    assert len(results) == 12
    assert all(row["passed"] for row in results.values()), results


def test_invalid_plan_while_moving_leaves_current_plan_intact_and_skips_auto_home():
    case = cases("rs")[2]
    sim = SimulatedArm("rs", case.start)
    ctrl = RebotArmEndPose(sim)
    ctrl.start()
    assert submit(ctrl, case, poses(sim, case)[1])
    for _ in range(90):
        sim.step()
    old = ctrl._stream.path
    assert not ctrl.move_to_pose(9., 0., 0.)
    assert ctrl._stream.path is old and ctrl.is_moving()
    assert "Unreachable" in ctrl.last_error
    before = sim.reference.copy()
    with patch.object(ctrl, "safe_home") as home:
        ctrl.end()
        home.assert_not_called()
    np.testing.assert_array_equal(before, sim.reference)
    assert not ctrl.wait_until_idle(0)


def test_model_and_mode_rejections_precede_any_connection():
    case = cases("dm")[0]
    sim = SimulatedArm("dm", case.start)
    ctrl = RebotArmEndPose(sim)
    assert ctrl._arm_control_mode == "posvel"
    assert not ctrl.move_to_ik(0., 0., 0.)
    with pytest.raises(ValueError, match="no torque"):
        RebotArmEndPose(sim, identified_urdf="not-even-read.urdf")
    with pytest.raises(ValueError, match="no torque"):
        RebotArmEndPose(sim, compensation=Compensation())
    sim.arm.joint_names.reverse()
    with pytest.raises(ValueError, match="joint order"):
        RebotArmEndPose(sim)
    assert not sim.connected and not sim.writes


@pytest.mark.parametrize("variant", ["rs", "dm"])
def test_encoder_zero_tolerance_never_extends_command_limits(variant):
    sign = 1 if variant == "rs" else -1
    # Both arms fold tightly at zero. A J3 reading can be inside its
    # encoder tolerance but still violate physical clearance.
    blocked = sign * np.array([0., -.002, -.01, 0., 0., 0.])
    with pytest.raises(RuntimeError, match="collision"):
        RebotArmEndPose(SimulatedArm(variant, blocked)).start()
    q = sign * np.array([.15, -.002, 1.24, -.25, .25, -.22])
    sim = SimulatedArm(variant, q)
    ctrl = RebotArmEndPose(sim)
    ctrl.start()
    sim.step()
    expected = q.copy()
    expected[1] = 0.
    np.testing.assert_array_equal(sim.reference, expected)
    assert not ctrl.follow_joint_trajectory([q])
    assert not ctrl.move_linear_pose(0., 0., .1, roll=.1)
    ctrl.end(home=False)
    with pytest.raises(RuntimeError, match="limits"):
        q[1] = -.15 * sign
        RebotArmEndPose(SimulatedArm(variant, q)).start()


@pytest.mark.parametrize("variant,mode", PROFILES)
def test_zero_offset_takes_over_without_a_position_kick(variant, mode):
    from dataclasses import replace
    case = cases(variant)[1]
    start = case.start.copy()
    start[1] = 0.
    bias = np.zeros(6)
    bias[1] = -.002 if variant == "rs" else .002
    sim = SimulatedArm(variant, start, options=replace(case.options, encoder_bias_rad=bias))
    ctrl = RebotArmEndPose(sim, arm_control_mode=mode)
    nominal = sim.applied.copy()
    ctrl.start()
    try:
        assert sim.data.qpos[1] == 0. and sim.feedback[0][1] == bias[1]
        sim.step()
        np.testing.assert_allclose(sim.reference, start)
        assert abs(sim.applied[1] - nominal[1]) < .02
        if mode == "mit":
            assert sim.kp[1] == 0.
            np.testing.assert_array_equal(sim.kp[2:], sim.arm._mit_kp[2:])
        else:
            assert 0. < sim.vlim[1] < sim.vlim[0]
        for _ in range(300):
            sim.step()
        if mode == "mit":
            np.testing.assert_array_equal(sim.kp, sim.arm._mit_kp)
        else:
            assert sim.vlim[1] == sim.vlim[0]
        assert ctrl.last_error is None and sim.control_loop_active
    finally:
        ctrl.end(home=False)


def test_wait_timeout_does_not_cancel_and_homing_timeout_does_not_force_zero():
    case = cases("rs")[1]
    sim = SimulatedArm("rs", case.start)
    ctrl = RebotArmEndPose(sim)
    ctrl.start()
    sim.step()
    assert submit(ctrl, case, poses(sim, case)[1])
    assert not ctrl.wait_until_idle(.001) and ctrl.is_moving()
    ctrl.safe_home(timeout=.002)
    assert "Homing timeout" in ctrl.last_error
    np.testing.assert_array_equal(sim.reference, case.start)
    assert not sim.arm.enabled and not sim.control_loop_active
    ctrl.end()


def test_temperature_protection_owns_its_exit():
    case = cases("rs")[1]
    sim = SimulatedArm("rs", case.start)
    ctrl = RebotArmEndPose(sim)
    ctrl.start()
    sim.step()
    sim.temperature_stop_reason = "overheat"
    assert not ctrl.wait_until_idle(0)
    assert not submit(ctrl, case, poses(sim, case)[1])
    with patch.object(ctrl, "safe_home") as home:
        ctrl.end()
        home.assert_not_called()


def test_gripper_frame_loss_precedes_next_arm_write():
    case = cases("rs")[1]
    sim = SimulatedArm("rs", case.start)
    sim.has_gripper = True
    gripper = Mock()
    gripper.read_hold_positions.return_value = [.1]
    gripper.read_motion_feedback.side_effect = RuntimeError("gripper stale")
    sim.groups["gripper"] = gripper
    ctrl = RebotArmEndPose(sim)
    ctrl.start()
    sim.step()
    assert sim.writes == 1
    sim.step()
    assert sim.writes == 1 and not sim.arm.enabled and "gripper stale" in ctrl.last_error
    ctrl.end()


@pytest.mark.parametrize("variant, mode", [("rs", "mit"), ("dm", "posvel")])
def test_equal_time_closed_loop_improvement(variant, mode):
    case = next(c for c in cases(variant) if c.name == "timed")
    a, b = [run_motion(variant, mode, case, label) for label in ("A", "B")]
    for row in a, b:
        assert row["fault"] is None
        assert row["reference_s"] == pytest.approx(2.)
        assert row["limit_ticks"] == row["collision_ticks"] == 0
    assert b["final_mm"] < .6
    assert b["common_rms_mm"] < a["common_rms_mm"]
    assert b["peak_jerk"] < a["peak_jerk"] * .3
    assert b["reference_jerk"] <= 20.001
    assert b["window_settled"]
    assert abs(b["peak_speed"] - a["peak_speed"]) < .08


@pytest.mark.parametrize("variant, mode", PROFILES)
def test_normal_exit_parks_inside_both_j2_j3_limits(variant, mode):
    case = cases(variant)[1]
    sim = SimulatedArm(variant, case.start, options=case.options)
    ctrl = RebotArmEndPose(sim, arm_control_mode=mode)
    ctrl.start()
    sim.step()
    wait = ctrl.wait_until_idle

    def clock(timeout):
        for _ in range(round(timeout / sim.dt)):
            sim.step()
            if not ctrl.is_moving():
                return wait(0)
        return False

    with patch.object(ctrl, "wait_until_idle", side_effect=clock):
        ctrl.end()
    assert ctrl.last_error is None and not sim.arm.enabled
    assert np.max(np.abs(sim.data.qpos)) < .01
    assert (sim.data.qpos > sim.model.lowerPositionLimit[:6]).all()
    assert (sim.data.qpos < sim.model.upperPositionLimit[:6]).all()
    np.testing.assert_allclose(sim.reference[1:3], [.005, .005] if variant == "rs" else [-.005, -.005])


@pytest.mark.parametrize("variant", ["rs", "dm"])
def test_gravity_compensation_uses_selected_model_and_timeout_never_sends_zero(variant):
    from reBotArm_control_py.controllers import GravityCompensation
    from reBotArm_control_py.dynamics import MotionDynamics
    case = cases(variant)[1]
    sim = SimulatedArm(variant, case.start)
    ctrl = GravityCompensation(sim)
    with patch("reBotArm_control_py.controllers.gravity_compensation.time.sleep"):
        ctrl.start()
    sim.step()
    np.testing.assert_allclose(sim.ff, MotionDynamics(sim.model).gravity(case.start), atol=1.e-9)
    np.testing.assert_array_equal(sim.reference, case.start)
    assert sim.arm.mode == "mit"
    ctrl.end()
    with pytest.raises(TimeoutError):
        ctrl.safe_home(timeout=.001)
    assert not sim.arm.enabled and not sim.control_loop_active
    np.testing.assert_allclose(sim.reference, case.start, atol=1.e-4)


def test_gravity_rejects_external_dm_fit_without_explicit_mode_before_connecting():
    from reBotArm_control_py.controllers import GravityCompensation
    sim = SimulatedArm("dm", cases("dm")[0].start)
    with pytest.raises(ValueError, match="MIT"):
        GravityCompensation(sim, identified_urdf="not-read.urdf")
    ctrl = GravityCompensation(sim, identified_urdf="invalid-file.urdf", arm_control_mode="mit")
    with pytest.raises(FileNotFoundError):
        ctrl.start()
    assert not sim.connected and not sim.arm.enabled


def test_external_control_stop_cancels_arrival_and_homing():
    case = cases("rs")[1]
    sim = SimulatedArm("rs", case.start)
    ctrl = RebotArmEndPose(sim)
    ctrl.start()
    assert submit(ctrl, case, poses(sim, case)[1])
    sim.step()
    sim.stop_control_loop()
    assert not ctrl.is_moving() and not ctrl.wait_until_idle(0)
    assert "stopped" in ctrl.last_error
    with patch.object(ctrl, "safe_home") as home:
        ctrl.end()
        home.assert_not_called()


def test_servo_fault_during_planning_retains_original_diagnosis():
    case = cases("dm")[1]
    sim = SimulatedArm("dm", case.start)
    ctrl = RebotArmEndPose(sim)
    ctrl.start()
    sim.step()

    def interruption(*args, **kwargs):
        sim.lost = True
        sim.step()
        raise ValueError("failed to plan")

    with patch.object(ctrl._planner, "pose_path", side_effect=interruption):
        assert not submit(ctrl, case, poses(sim, case)[1])
    assert "missing feedback" in ctrl.last_error
    assert not sim.arm.enabled
    ctrl.end()


def test_opt_in_posvel_phase_lead_has_no_torque_and_reduces_timed_lag(tmp_path):
    from reBotArm_control_py.simulation.recordings import load_traces
    case = next(c for c in cases("dm") if c.name == "timed")
    sim = SimulatedArm("dm", case.start)
    for mode, lead in (("mit", .015), ("posvel", -.1), ("posvel", np.nan)):
        with pytest.raises(ValueError):
            RebotArmEndPose(sim, arm_control_mode=mode, posvel_lead_s=lead)
    RebotArmEndPose(sim, posvel_lead_s=.05)
    result = run_motion("dm", "posvel", case, "Bv", posvel_lead_s=.015,
                        output=tmp_path / "dm-posvel_timed_Bv.csv.gz")
    base = run_motion("dm", "posvel", case, "B")
    assert result["fault"] is None and result["window_settled"]
    assert result["reference_s"] == pytest.approx(base["reference_s"])
    assert result["common_rms_mm"] < .7 * base["common_rms_mm"]
    assert result["reference_jerk"] <= 20.00001
    assert result["peak_feedforward_nm"] == [0.]*6
    assert not result["command_limit_ticks"] and not result["collision_ticks"]
    traces = load_traces(tmp_path, [result], "dm-posvel", "timed")
    assert len(traces["Bv"]["time_s"]) == result["samples"]
    invalid = run_motion("dm", "posvel", case, "Bv")
    assert invalid["fault"] and not invalid["accepted"]
    assert not load_traces(tmp_path, [invalid], "dm-posvel", "timed")


def test_quantized_feedback_lower_rate_and_offline_preflight():
    from reBotArm_control_py.simulation.plant import SimulationOptions
    from reBotArm_control_py.simulation.preflight import check_pose
    options = SimulationOptions(rate_hz=250., position_step=.0004, velocity_step=.02, mit_command_step=.0004)
    sim = SimulatedArm("rs", cases("rs")[1].start, options=options)
    ctrl = RebotArmEndPose(sim)
    ctrl.start()
    try:
        sim.step()
        assert sim.dt == .004
        q, v = sim.feedback
        np.testing.assert_allclose(q / .0004 - .5, np.round(q / .0004 - .5))
        np.testing.assert_allclose(v / .02, np.round(v / .02))
        np.testing.assert_allclose(sim.decoded_reference / .0004, np.round(sim.reference / .0004))
    finally:
        ctrl.end(home=False)
    start = [8, 44, 71, -14, 14, -12]
    check = check_pose("rs", start, delta_mm=[5, 0, 0])
    assert check["offline_only"] and check["final_error_mm"] < 2.
    with pytest.raises(ValueError, match="limit"):
        check_pose("dm", start)
    with pytest.raises(ValueError, match="Unreachable"):
        check_pose("rs", start, delta_mm=[5000, 0, 0])


def test_timing_probe_distinguishes_in_motion_and_rest_handoffs():
    from reBotArm_control_py.simulation.timing import _handoff

    case = next(item for item in cases("rs") if item.name == "retarget")
    sim = SimulatedArm("rs", case.start)
    targets = poses(sim, case)[1]
    ctrl = RebotArmEndPose(sim)
    ctrl.start()
    try:
        assert submit(ctrl, case, targets)
        assert not _handoff(ctrl)["joined_in_motion"]
        for _ in range(150):
            sim.step()
        assert submit(ctrl, case, targets, 1)
        count = sim.writes
        info = _handoff(ctrl)
        assert info["joined_in_motion"] and info["start_speed_rad_s"] > 0.
        assert info["remaining_phase_ms"] > 0. and sim.writes == count
        # A requested straight path waits for a stationary handoff.
        goal = targets[1].translation + np.array([0., 0., .001])
        for _ in range(100):
            sim.step()
        assert ctrl.move_linear_pose(*goal, duration=1.)
        assert not _handoff(ctrl)["joined_in_motion"]
    finally:
        ctrl.end(home=False)


@pytest.mark.parametrize("variant,mode", PROFILES)
def test_preflight_reports_simulated_stop_deflection_separately_from_commands(variant, mode):
    from reBotArm_control_py.simulation.preflight import check_pose

    result = check_pose(variant, np.zeros(6), mode=mode)
    assert result["offline_only"] and result["final_error_mm"] <= 2.
    assert 0. <= max(result["peak_mechanical_excess_rad"]) < 1.e-5
    assert bool(result["mechanical_limit_ticks"]) == (max(result["peak_mechanical_excess_rad"]) > 0.)
    outside = np.zeros(6)
    outside[1] = -.1 if variant == "rs" else .1
    with pytest.raises(ValueError, match="Joint limit"):
        check_pose(variant, np.zeros(6), mode=mode, target_deg=outside)
