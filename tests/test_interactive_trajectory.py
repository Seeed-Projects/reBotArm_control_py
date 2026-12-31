"""Shared local defaults, interactive feedback and offline checks for 7–12 and 14/15."""
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import threading
from unittest.mock import Mock

import numpy as np
import pytest

from example import b601_drawing as drawing
from example import b601_interactive as shared
from example import rs_hand_guidance as guidance
from reBotArm_control_py.actuator import RebotArm, load_cfg
from reBotArm_control_py.controllers import GravityCompensation, RebotArmEndPose
from reBotArm_control_py.controllers.hand_guiding import PolicyIKHandGuiding


ik = import_module("example.7_arm_ik_control")
cli = import_module("example.8_arm_traj_control")
gravity = import_module("example.9_gravity_compensation")
lock = import_module("example.10_gravity_compensation_lock")
MODEL = Path(__file__).resolve().parents[1] / "urdf/RS/identified/ReBot_Arm_RS_121.urdf"


@pytest.fixture(autouse=True)
def no_hardware(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected device access")

    for method in ("connect", "_make_controller", "start_control_loop", "get_state"):
        monkeypatch.setattr(RebotArm, method, forbidden)
    monkeypatch.setattr(RebotArmEndPose, "start", forbidden)
    monkeypatch.setattr(GravityCompensation, "start", forbidden)
    monkeypatch.setattr(shared, "RS_DEFAULT", tmp_path / "interactive.yaml")


@pytest.fixture
def paired(tmp_path):
    ctrl = shared.MeasuredMotion(RebotArm("rebotarm_rs.yaml", rate=250), identified_urdf=MODEL)
    urdf = tmp_path / "selected.urdf"
    urdf.write_bytes(MODEL.read_bytes())
    profile = tmp_path / "selected.mit.yaml"
    profile.write_bytes(shared.MITProfile.current(ctrl).edit(0, kp=160.).encode())
    shared.RS_DEFAULT.write_text(f"identified_urdf: {urdf.name}\nmit_profile: {profile.name}\n")
    return urdf, profile


@pytest.mark.parametrize("name,selection", [
    ("14_tcp_point_orbit", ["--arm", "rs"]),
    ("15_cartesian_square_lin", ["--config", "rebotarm_rs.yaml"]),
])
def test_drawing_uses_shared_pair_and_profile_rate(name, selection, paired, monkeypatch, tmp_path):
    entry = import_module("example." + name)
    execute = Mock()
    monkeypatch.setattr(drawing, "execute", execute)
    monkeypatch.chdir(tmp_path)
    argv = [*selection, "--policyik-full", "--check-only"]
    assert entry.main(argv) == 0
    ctrl, args = execute.call_args.args[:2]
    assert (args.identified_urdf, args.mit_profile) == paired
    assert ctrl.rebotarm.rate == 250. and ctrl._drive.profile.kp[0] == 160.
    assert ctrl.dynamics.urdf_sha256 == sha256(paired[0].read_bytes()).hexdigest()
    assert ctrl.mit_profile_sha256 == sha256(paired[1].read_bytes()).hexdigest()
    execute.reset_mock()
    assert entry.main([*argv, "--rate", "500"]) == 1
    paired[0].write_bytes(paired[0].read_bytes() + b"\n")
    assert entry.main(argv) == 1
    execute.assert_not_called()


@pytest.mark.parametrize("arm,extra", [
    ("rs", ["--no-local-pair"]), ("rs", ["--control-mode", "posvel"]),
    ("dm", ["--control-mode", "mit"]), ("rs", ["--identified-urdf", "other.urdf"]),
    ("rs", ["--identified-npz", "other.npz"]), ("rs", ["--mit-profile", "other.yaml"]),
    ("rs", ["--identified-urdf", "other.urdf", "--mit-profile", "other.yaml"]),
])
def test_drawing_skips_local_pair_for_other_modes_and_manual_inputs(arm, extra):
    shared.RS_DEFAULT.write_text("incomplete: true\n")
    cfg = load_cfg(f"rebotarm_{arm}.yaml")
    args = drawing.options("rectangle", ["--arm", arm, *extra])
    before = vars(args).copy()
    drawing._apply_local_pair(args, cfg, args.control_mode or cfg["arm_control_mode"])
    assert vars(args) == before


@pytest.mark.parametrize("entry", [ik, cli, gravity, lock])
def test_no_args_use_local_pair_without_working_directory_dependency(entry, paired, monkeypatch, tmp_path):
    urdf, profile = paired
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    captured = []
    if entry in (gravity, lock):
        monkeypatch.setattr(entry, "run_guided", captured.append)
    else:
        monkeypatch.setattr(RebotArmEndPose, "start", lambda ctrl: captured.append(ctrl))
        monkeypatch.setattr("builtins.input", lambda _: "q")
    assert entry.main() == 0
    ctrl, = captured
    expected = {gravity: PolicyIKHandGuiding, lock: lock.RSVelocityLock}
    assert type(ctrl) is expected.get(entry, shared.MeasuredMotion)
    assert ctrl.rebotarm.rate == 250.
    assert ctrl.dynamics.urdf_sha256 == sha256(urdf.read_bytes()).hexdigest()
    assert ctrl.mit_profile_sha256 == sha256(profile.read_bytes()).hexdigest()
    assert ctrl._drive.profile.kp[0] == 160.


@pytest.mark.parametrize("entry", [ik, cli, gravity, lock])
def test_mismatched_or_missing_selected_model_never_starts(entry, paired):
    urdf, _ = paired
    urdf.write_bytes(urdf.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA256"):
        entry.main()
    urdf.rename(urdf.with_suffix(".old"))
    with pytest.raises(FileNotFoundError):
        entry.main()


def test_local_defaults_only_when_selected_for_rs(monkeypatch):
    assert type(shared.make_controller()) is RebotArmEndPose
    guide = gravity.make_controller()
    assert type(guide) is PolicyIKHandGuiding and guide.mit_profile_sha256 is None
    np.testing.assert_array_equal(guide._hold_kp, guide.rebotarm.arm._mit_kp)
    locked = lock.make_controller()
    assert type(locked) is lock.RSVelocityLock and locked.mit_profile_sha256 is None
    np.testing.assert_array_equal(locked._hold_kp, guide._hold_kp)
    assert (locked.GUIDE_KP, locked.GUIDE_KD, locked.TRANSITION_S) == (8., 1., .5)
    shared.RS_DEFAULT.write_text("identified_urdf: missing.urdf\n")
    with pytest.raises(ValueError, match="mit_profile"):
        shared.make_controller()
    monkeypatch.setattr(shared, "load_cfg", lambda: load_cfg("rebotarm_dm.yaml"))
    assert shared.local_pair() == (None, None)


def test_explicit_overrides_and_single_joint_switch(paired, monkeypatch):
    ctrl = shared.make_controller(MODEL)
    assert type(ctrl) is RebotArmEndPose and ctrl.mit_profile_sha256 is None
    assert ctrl.rebotarm.rate == load_cfg()["rate"]
    with pytest.raises(SystemExit):
        cli.main(["--mit-profile", str(paired[1])])
    monkeypatch.setattr(gravity, "ENABLED_JOINTS", ["joint1"])
    basic = gravity.make_controller()
    assert type(basic) is GravityCompensation and basic._enabled_joints == ["joint1"]
    monkeypatch.setattr(lock, "ENABLED_JOINTS", ["joint1"])
    subset = lock.make_controller()
    assert type(subset) is lock.VelocityLockGravityCompensation and subset._enabled_joints == ["joint1"]


def test_check_only_ik_and_gravity(paired, capsys):
    assert ik.main(["--check-only", ".3", "0", ".4"]) == 0
    with pytest.raises(ValueError, match="输入"):
        ik.main(["--check-only", ".3", "0", ".4", "0", "0", "0", "2"])
    assert gravity.main(["--check-only"]) == 0
    assert lock.main(["--check-only"]) == 0
    output = capsys.readouterr().out
    assert "PolicyIK" in output and "重力前馈" in output and "未连接设备" in output
    shared.RS_DEFAULT.rename(shared.RS_DEFAULT.with_suffix(".old"))
    assert gravity.main(["--check-only"]) == 0
    assert "硬件配置" in capsys.readouterr().out


@pytest.mark.parametrize("impedance", [False, True])
def test_rs_guidance_uses_same_validated_model_and_hold_gains_as_9(paired, monkeypatch, impedance):
    urdf, profile = paired
    expected = gravity.make_controller()
    run = Mock()
    monkeypatch.setattr(guidance, "run", run)
    monkeypatch.setattr(guidance.sys, "argv", ["example", "--preflight"])
    assert guidance.main(impedance=impedance) == 0
    args, _, model, _, joints, _ = run.call_args.args
    assert args.urdf == urdf and args.home_rate_hz == 250.
    assert args.urdf_sha256 == expected.dynamics.urdf_sha256
    assert args.mit_profile_sha256 == sha256(profile.read_bytes()).hexdigest()
    np.testing.assert_array_equal([j.kp for j in joints], expected._hold_kp)
    np.testing.assert_array_equal([j.kd for j in joints], np.minimum(expected._hold_kd, expected._wire_kd))
    q = np.array([.15, .4, .6, -.2, .15, .1])
    np.testing.assert_allclose(run.call_args.kwargs["gravity_fn"](q), expected.dynamics.gravity(q))
    np.testing.assert_allclose(model.armature, expected.dynamics.model.armature)
    run.reset_mock()
    urdf.write_bytes(urdf.read_bytes() + b"\n")
    with pytest.raises(SystemExit):
        guidance.main(impedance=impedance)
    run.assert_not_called()
    monkeypatch.setattr(guidance.sys, "argv", ["example", "--preflight", "--urdf", str(MODEL)])
    assert guidance.main(impedance=impedance) == 0
    assert run.call_args.args[0].mit_profile_sha256 is None


def test_interactive_positions_from_servo_only(monkeypatch):
    robot = RebotArm("rebotarm_rs.yaml")
    ctrl = RebotArmEndPose(robot)
    q = np.array([.01, .4, .7, .1, 0., .02])
    ctrl._reset(q)
    ctrl._running, ctrl._takeover = True, False
    monkeypatch.setattr(robot.arm, "read_motion_feedback", lambda **kw: (q.copy(), np.zeros(6)))
    monkeypatch.setattr(robot.gripper, "read_motion_feedback", lambda **kw: (np.array([.17]), np.zeros(1)))
    ctrl._playback(.002)
    arm, gripper = ctrl.measured_positions()
    assert gripper == .17
    np.testing.assert_array_equal(arm, q)
    arm[0] = 1.
    assert ctrl.measured_positions()[0][0] == q[0]
    ctrl._fault = "repeated stale feedback"
    with pytest.raises(RuntimeError, match="repeated stale feedback"):
        ctrl.measured_positions()


def test_failure_shows_planner_reason_and_feedback(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    robot = Mock(temperature_stop_reason=None, control_loop_error=None, control_loop_active=True, rate=500.)
    ctrl = Mock(last_error="Cartesian path contains an unsolved IK sample", rebotarm=robot, mit_profile_sha256=None)
    ctrl.dynamics.urdf_sha256 = None
    ctrl.measured_positions.return_value = (np.deg2rad([1, 2, 3, 4, 5, 6]), .17)
    ctrl.move_to_traj.return_value = False
    lines = iter(["state", "0.3 0 0.4 0 0 0.5", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    shared.interactive(ctrl, 8)
    ctrl.move_to_traj.assert_called_once_with(x=.3, y=0., z=.4, roll=0., pitch=0., yaw=.5, duration=2.)
    robot.get_state.assert_not_called()
    text = capsys.readouterr().out
    assert "unsolved IK sample" in text and "1.0, 2.0, 3.0, 4.0, 5.0, 6.0" in text
    assert "尝试关节回零" in text and "不自动回零" not in text and "0.170" in text
    (report,) = (tmp_path / "logs/b601_shapes").glob("*-traj8.failure.json")
    saved = json.loads(report.read_text())
    assert saved["target"]["yaw"] == .5 and saved["reason"] == ctrl.last_error
    np.testing.assert_allclose(np.rad2deg(saved["measured_rad"]), np.arange(1, 7))


def test_stopped_loop_reports_cause_without_submitting(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    robot = RebotArm("rebotarm_rs.yaml")
    ctrl = RebotArmEndPose(robot)
    ctrl._fault = "Invalid drive velocity"
    monkeypatch.setattr(ctrl, "move_to_traj", Mock())
    monkeypatch.setattr("builtins.input", lambda _: ".3 0 .4")
    with pytest.raises(RuntimeError, match="Invalid drive velocity"):
        shared.interactive(ctrl, 8)
    ctrl.move_to_traj.assert_not_called()
    (report,) = (tmp_path / "logs/b601_shapes").glob("*-traj8.failure.json")
    saved = json.loads(report.read_text())
    assert saved["reason"] == ctrl._fault and saved["measured_rad"] is None


@pytest.mark.parametrize("example", [7, 8])
@pytest.mark.parametrize("ending", ["q", "Ctrl+C", "planning interrupt", "fault"])
def test_exit_after_rejection_uses_live_hold_before_disconnect(example, ending, paired, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ctrl = shared.make_controller()
    robot = ctrl.rebotarm
    robot._ctrl_thread = threading.current_thread()
    ctrl._running = ctrl._loop_started = robot._running = True
    monkeypatch.setattr(ctrl, "start", lambda: None)
    events = []

    def reject(**target):
        ctrl.last_error = "unsolved IK sample"
        if ending == "planning interrupt":
            raise KeyboardInterrupt
        return False

    def hold():
        ctrl.check_operator_session()
        events.append("hold")

    def home():
        assert ctrl.last_error == "unsolved IK sample"
        events.append("home")
        ctrl.last_error = None  # A successful _submit installs the new path.

    def read(_):
        if ctrl.last_error is None:
            return "0 0 0 0 0 0"
        if ending == "Ctrl+C":
            raise KeyboardInterrupt
        if ending == "fault":
            robot.control_loop_error = RuntimeError("drive fault")
        return "q"

    monkeypatch.setattr("builtins.input", read)
    monkeypatch.setattr(ctrl, "move_to_ik" if example == 7 else "move_to_traj", reject)
    monkeypatch.setattr(ctrl, "hold_for_operator", hold)
    monkeypatch.setattr(ctrl, "_return_home", home)
    monkeypatch.setattr(ctrl, "end", lambda *, home: events.append(("end", home)))
    monkeypatch.setattr(shared.b601_exit, "_retry", lambda *_: pytest.fail("unexpected retry"))
    if ending == "fault":
        with pytest.raises(RuntimeError, match="drive fault"):
            shared.run_interactive(ctrl, example)
        assert events == [("end", False)]
    else:
        shared.run_interactive(ctrl, example)
        assert events == ["hold", "home", ("end", False)]
    report, = (tmp_path / "logs/b601_shapes").glob("*.home.json")
    info = json.loads(report.read_text())
    assert info["previous_error"] == "unsolved IK sample"
    assert info["home_confirmed"] == (ending != "fault")
    assert info["exit_command"] == ("Ctrl+C" if ending in ("Ctrl+C", "planning interrupt") else "q")


@pytest.mark.parametrize("target", [[".3", "0", ".4"], [".3", "0", ".4", "0", "0", ".5"]])
def test_check_only_trajectory(target, capsys):
    assert cli.main(["--check-only", *target]) == 0
    assert "未连接设备" in capsys.readouterr().out


def test_check_only_with_paired_profile_and_home_feedback(tmp_path, capsys):
    ctrl = shared.MeasuredMotion(RebotArm("rebotarm_rs.yaml", rate=250), identified_urdf=MODEL)
    profile = tmp_path/"test.mit.yaml"
    profile.write_bytes(shared.MITProfile.current(ctrl).encode())
    # Case 15 final feedback on 2026-12-30, in degrees.
    args = ["--identified-urdf", str(MODEL), "--mit-profile", str(profile),
            "--start-deg", "-0.1318", "0.3955", "0.5713", "0.1538", "-0.022", "-0.0879"]
    assert cli.main(args + ["--check-only", ".3", "0", ".4", "0", "0", ".5"]) == 0
    text = capsys.readouterr().out
    assert "250.0 Hz" in text and "未连接设备" in text
    with pytest.raises(SystemExit):
        cli.main(args)
    with pytest.raises(ValueError, match="Unreachable"):
        cli.main(args + ["--check-only", "10", "0", "0"])
