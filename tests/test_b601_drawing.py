"""PolicyIK geometry, continuous IK and the device-free 14/15 entry points."""
import csv
import hashlib
import importlib
import io
from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest

from example import b601_drawing as drawing
from example.b601_paths import orbit_steps, rectangle_steps, vertices
from reBotArm_control_py.actuator import RebotArm


@pytest.fixture(autouse=True)
def isolate_drawing_defaults(monkeypatch, tmp_path):
    # Nominal geometry/servo tests must not pick up the operator's calibration.
    monkeypatch.setattr("example.b601_interactive.RS_DEFAULT", tmp_path / "interactive.yaml")


def test_policyik_full_orbit_preserves_all_six_sequences_after_ik():
    args = drawing.options("orbit", ["--arm", "rs", "--policyik-full", "--check-only"])
    assert args.max_joint_speed_deg_s == 45. and args.cycles == 1 and args.home
    steps = list(orbit_steps(args))
    assert [s.name for s in steps] == ["CENTER", "CONE", "PITCH", "YAW", "ROLL", "CIRCLE-YZ", "CIRCLE-XY"]
    assert [s.orbit.intervals for s in steps[1:]] == [144, 72, 72, 72, 144, 144]
    ctrl = drawing.DrawingController(RebotArm("rebotarm_rs.yaml", rate=250.),
                                     limits=drawing.MotionLimits(velocity=np.deg2rad(45.)))
    ctrl._prepare_geometry()
    preview = drawing._PlanningOnly(ctrl._planner, np.zeros(6), 0.)
    steps[0].submit(preview)
    for step in steps[1:]:
        step.submit(preview)
        path = preview.path
        turns = np.array([step.orbit.turns(t / path.duration) for t in path.times])
        # Every original waypoint must be a spline knot, including both
        # half-turn ramps. Supplementary IK knots are allowed between them.
        spiral = step.name in ("CONE", "CIRCLE-YZ", "CIRCLE-XY")
        for k in range(1, 145 if spiral else 73):
            phase = k / (48 if spiral else 36)
            index = np.argmin(abs(turns - phase))
            assert abs(turns[index] - phase) < 1e-12
            angle = 2. * np.pi * phase
            xyz, rpy = np.array([.3, 0., .3]), np.array([0., 25., 0.])
            if spiral:
                envelope = .5 - .5 * np.cos(np.pi * min(1., k / 24., (144 - k) / 24.))
                offset = envelope * np.array([np.cos(angle), np.sin(angle)])
                if step.name == "CONE":
                    rpy[1:] += 25. * offset
                else:
                    axis = 1 if step.name == "CIRCLE-YZ" else 0
                    xyz[axis:axis+2] += .06 * offset
            else:
                axis = {"PITCH": 1, "YAW": 2, "ROLL": 0}[step.name]
                rpy[axis] += (50. if axis == 0 else 25.) * np.sin(angle)
            pose = ctrl._planner.pose(path.sample(path.times[index]).q)
            np.testing.assert_allclose(pose.translation, xyz, atol=1e-7, rtol=0.)
            np.testing.assert_allclose(pose.rotation, pin.rpy.rpyToMatrix(np.deg2rad(rpy)), atol=1e-7, rtol=0.)


def test_policyik_full_squares_and_explicit_overrides():
    args = drawing.options("rectangle", ["--policyik-full"])
    assert args.max_joint_speed_deg_s == 40. and args.cycles == 1 and args.home
    steps = list(rectangle_steps(args))
    assert [s.name for s in steps] == [f"{plane}_{tag}" for plane in ("FRONT", "BASE")
                                      for tag in ("START", "E1", "E2", "E3", "E4")]
    np.testing.assert_allclose(np.array([s.xyz for s in steps]) * 1000., [
        [300, 80, 440], [300, -80, 440], [300, -80, 280], [300, 80, 280], [300, 80, 440],
        [360, 80, 80], [360, -80, 80], [200, -80, 80], [200, 80, 80], [360, 80, 80]])
    np.testing.assert_allclose(np.rad2deg([s.rpy for s in steps]), [[0, 0, 0]] * 5 + [[0, 90, 0]] * 5)
    assert [s.line_from is None for s in steps] == [True, False, False, False, False] * 2
    for extra in ([], ["--policyik-full", "--planes", "front", "--mode", "circle"]):
        args = drawing.options("orbit", extra)
        assert [s.name for s in orbit_steps(args)] == ["CENTER", "CIRCLE-YZ"]
    assert drawing.options("rectangle", []).planes == ["front"]


@pytest.mark.parametrize("kind,last", [("orbit", "CIRCLE-XY"), ("rectangle", "BASE_E4")])
def test_policyik_full_uses_selected_local_dynamics(kind, last, monkeypatch, capsys):
    monkeypatch.setattr(RebotArm, "connect", lambda *_: pytest.fail("Unexpected device access"))
    monkeypatch.setattr(RebotArm, "_make_controller", lambda *_: pytest.fail("Unexpected device access"))
    model = Path(__file__).resolve().parents[1] / "urdf/RS/identified/ReBot_Arm_RS_121.urdf"
    argv = ["--arm", "rs", "--policyik-full", "--check-only", "--identified-urdf", str(model)]
    assert drawing.main(kind, argv) == 0
    out = capsys.readouterr().out
    assert "rs-static" in out and hashlib.sha256(model.read_bytes()).hexdigest()[:12] in out
    assert last in out and "HOME" in out and "未连接设备" in out


@pytest.mark.parametrize("plane", ["front", "base"])
def test_rectangles_follow_policyik_order_and_close(plane):
    center = (.3, 0., .36) if plane == "front" else (.28, 0., .08)
    corners = vertices(plane, center, .06, .04)
    expected = np.array([[.03, .02], [-.03, .02], [-.03, -.02], [.03, -.02], [.03, .02]])
    delta = corners - np.array(center)
    np.testing.assert_allclose(delta[:, [1, 2 if plane == "front" else 0]], expected, atol=1e-12)
    np.testing.assert_array_equal(delta[:, 0 if plane == "front" else 2], 0.)
    args = drawing.options("rectangle", ["--planes", plane, "--width", ".06", "--height", ".04"])
    first = list(rectangle_steps(args))
    assert [s.xyz for s in first] == corners
    assert list(rectangle_steps(args, repeat=True)) == first[1:]
    for s in first[1:]:
        assert s.deviation(np.mean([s.xyz, s.line_from], axis=0), .5) < 1e-12
        assert s.deviation(np.array(center), .5) >= .0199
    args.planes = ["front", "base"]
    assert len(list(rectangle_steps(args, repeat=True))) == 10


def test_both_orbits_match_fixed_tcp_and_full_radius_geometry():
    args = drawing.options("orbit", ["--mode", "both", "--planes", "front", "base"])
    steps = list(orbit_steps(args))
    assert [s.name for s in steps] == ["CENTER", "CONE", "PITCH", "YAW", "ROLL", "CIRCLE-YZ", "CIRCLE-XY"]
    assert list(orbit_steps(args, repeat=True)) == steps[1:]
    center, rpy = steps[0].xyz, np.array(steps[0].rpy)
    for s in steps[1:]:
        o = s.orbit
        u = np.linspace(0., 1., 301)
        assert np.min(np.diff([o.turns(t) for t in u])) > 0
        for t in (0., 1.):
            pose = o.pose(center, rpy, o.turns(t))
            np.testing.assert_allclose(pose.translation, center, atol=1e-12)
            np.testing.assert_allclose(pose.rotation, pin.rpy.rpyToMatrix(rpy), atol=1e-12)
        quarter = o.pose(center, rpy, .75)
        if o.kind in ("YZ", "XY"):
            offset = [0., 0., -.06] if o.kind == "YZ" else [0., -.06, 0.]
            np.testing.assert_allclose(quarter.translation - center, offset, atol=1e-12)
            np.testing.assert_allclose(quarter.rotation, pin.rpy.rpyToMatrix(rpy), atol=1e-12)
            assert s.deviation(np.asarray(center), 0.) is None
            assert s.deviation(quarter.translation, .5) < 1e-12
        else:
            np.testing.assert_array_equal(quarter.translation, center)
            expected = rpy.copy()
            expected[{"CONE": 2, "PITCH": 1, "YAW": 2, "ROLL": 0}[o.kind]] -= o.amplitude
            np.testing.assert_allclose(quarter.rotation, pin.rpy.rpyToMatrix(expected), atol=1e-12)


@pytest.mark.parametrize("variant", ["rs", "dm"])
def test_circle_follows_fk_and_passes_interior_knots_without_stopping(variant):
    ctrl = drawing.DrawingController(RebotArm(f"rebotarm_{variant}.yaml"))
    ctrl._prepare_geometry()
    args = drawing.options("orbit", ["--radius", ".02", "--loops", "1"])
    test = drawing._PlanningOnly(ctrl._planner, np.zeros(6), 0.)
    approach, circle = orbit_steps(args)
    approach.submit(test)
    circle.submit(test)
    path = test.path
    for t in np.linspace(0., path.duration, 161):
        ref = path.sample(t)
        pose = ctrl._planner.pose(ref.q)
        o = circle.orbit
        target = o.pose(circle.xyz, circle.rpy, o.turns(t / path.duration))
        assert np.linalg.norm(pose.translation - target.translation) < .0003
        assert np.linalg.norm(pin.log3(target.rotation.T @ pose.rotation)) < .001
    for t in path.times[1:-1]:
        if .5 < o.turns(t / path.duration) < 1.5:
            assert np.linalg.norm(path.sample(t).v) > .01
    assert np.linalg.norm(path.sample(path.duration).v) < 1e-10


@pytest.mark.parametrize("variant", ["rs", "dm"])
@pytest.mark.parametrize("name", ["14_tcp_point_orbit", "15_cartesian_square_lin"])
def test_scripts_default_to_offline_without_connection(name, variant, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline commands must not open a device")
    monkeypatch.setattr(RebotArm, "connect", forbidden)
    monkeypatch.setattr(RebotArm, "_make_controller", forbidden)
    script = importlib.import_module("example." + name)
    assert script.main(["--arm", variant]) == 0
    out = capsys.readouterr().out
    assert ("250 Hz" if variant == "rs" else "200 Hz") in out
    assert "MIT 调参" not in out
    if variant == "rs":
        assert "动力学采用标称模型" in out
    assert "未连接设备" in out and "HOME" in out


def test_config_rate_override_and_bad_target(monkeypatch, capsys):
    monkeypatch.setattr(RebotArm, "connect", lambda *_: pytest.fail("Unexpected device access"))
    assert drawing.main("orbit", ["--config", "rebotarm_dm.yaml", "--check-only", "--no-home"]) == 0
    out = capsys.readouterr().out
    assert "500 Hz" in out and "B601-DM" in out and "HOME" not in out
    assert drawing.main("orbit", ["--arm", "dm", "--rate", "150", "--point", "4", "0", ".3"]) == 1
    out = capsys.readouterr()
    assert "150 Hz" in out.out and "CENTER" in out.err
    assert RebotArm("rebotarm_dm.yaml").rate == 500.


@pytest.mark.parametrize("argv", [
    ["--real"], ["--real", "--arm", "rs", "--sim"], ["--arm", "dm", "--real", "--check-only"],
    ["--real", "--arm", "rs", "--start-deg", *(["0"]*6)], ["--radius", "nan"],
    ["--point", "0", "0", "inf"], ["--loops", "0"], ["--log-csv", "unused.csv"],
])
def test_invalid_arguments_are_rejected_in_parser(argv):
    with pytest.raises(SystemExit) as error:
        drawing.options("orbit", argv)
    assert error.value.code == 2


@pytest.mark.parametrize("kind,arm,params,tag", [
    ("orbit", "rs", ["--radius", ".02", "--loops", "1"], "CIRCLE-YZ"),
    ("rectangle", "dm", ["--width", ".06", "--height", ".04"], "FRONT_E4"),
])
def test_simulated_run_logs_and_home(kind, arm, params, tag, tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    from tools.plot_b601_shapes import plot
    monkeypatch.setattr(RebotArm, "connect", lambda *_: pytest.fail("Unexpected device access"))
    file = tmp_path / "shape.csv"
    argv = ["--arm", arm, "--sim", "--log-csv", str(file), *params]
    assert drawing.main(kind, argv) == 0
    with file.open() as source:
        data = list(csv.DictReader(source))
    assert data[-1]["step"] in ("HOLD", "HOME") and any(r["step"] == "HOME" for r in data)
    trace = [r for r in data if r["step"] == tag and r["shape_mm"]]
    assert len(trace) > 20
    assert all(r["arm"] == arm for r in trace)
    assert max(float(r["sim_shape_mm"]) for r in trace) < 5.
    assert np.max(np.abs([float(data[-1][f"sim_q_{j}"]) for j in range(1, 7)])) < .01
    assert np.all(np.diff([float(r["t_s"]) for r in data]) > 0.)
    image, = plot(file)
    assert image.read_bytes().startswith(b"\x89PNG")
    size = file.stat().st_size
    assert drawing.main(kind, argv) == 1 and file.stat().st_size == size


@pytest.mark.parametrize("failure", ["interrupt", "timeout", "feedback", "write"])
def test_abnormal_exit_disarms_and_does_not_home(failure, monkeypatch):
    pytest.importorskip("mujoco")
    from reBotArm_control_py.simulation.plant import SimulatedArm
    sim = SimulatedArm("rs", np.zeros(6))
    ctrl = drawing.DrawingController(sim)
    args = drawing.options("orbit", ["--arm", "rs", "--sim", "--timeout", ".05"])
    step = sim.step

    def advance():
        if sim.writes >= 3:
            if failure == "interrupt":
                raise KeyboardInterrupt
            sim.lost = failure == "feedback"
            sim.fail_write = failure == "write"
        step()

    monkeypatch.setattr(sim, "step", advance)
    monkeypatch.setattr(ctrl, "safe_home", lambda **_: pytest.fail("Unexpected homing"))
    with pytest.raises(KeyboardInterrupt if failure == "interrupt" else RuntimeError):
        drawing.execute(ctrl, args, orbit_steps, sim, io.StringIO())
    assert not sim.control_loop_active and not sim.arm.enabled and not sim.connected
    assert sim.writes >= 3
    if failure in ("feedback", "write"):
        assert ctrl.last_error



@pytest.mark.parametrize("variant,angle", [("rs", "-0.15"), ("dm", "0.10")])
def test_encoder_offset_at_fold_uses_sdk_takeover(variant, angle, capsys):
    assert drawing.main("orbit", ["--arm", variant, "--check-only", "--start-deg",
                                  "0", angle, angle, "0", "0", "0"]) == 0
    assert "接管参考角" in capsys.readouterr().out


def test_folded_contact_is_reported_by_pair(capsys):
    assert drawing.main("orbit", ["--arm", "dm", "--check-only", "--start-deg",
                                  "0", "0", ".15", "0", "0", "0"]) == 1
    message = capsys.readouterr().err
    assert "link4" in message and "link2" in message



def test_measured_rs_arrival_tolerance_is_local_to_drawing(monkeypatch):
    from reBotArm_control_py.controllers import RebotArmEndPose

    monkeypatch.setattr(RebotArm, "connect", lambda *_: pytest.fail("Unexpected device access"))
    rs = RebotArm("rebotarm_rs.yaml")
    dm = RebotArm("rebotarm_dm.yaml")
    ctrl = drawing.DrawingController(rs)
    assert ctrl._home_threshold == pytest.approx(np.deg2rad(.2))
    assert RebotArmEndPose(rs)._home_threshold == drawing.DrawingController(dm)._home_threshold == .0015
    # Account for the 5 mrad parking inset and the dwell hysteresis.
    assert .005 + 1.2 * ctrl._home_threshold < .01


def test_rs_arrival_distinguishes_encoder_motion_from_velocity_noise():
    estimator = drawing.RSArrivalSpeed()
    # One quantization count, with reversing raw speed. Neither a moving
    # encoder with a quiet speed channel nor sustained reported speed is rest.
    for _ in range(40):
        for sign in (-1., 1.):
            result = estimator.update(np.full(6, sign * .0003835), np.full(6, sign * .14), .004)
    assert result.max() < .025
    for _ in range(40):
        result = estimator.update(np.full(6, .0003835), np.zeros(6), .004)
    assert result.min() > .025
    for _ in range(80):
        result = estimator.update(np.zeros(6), np.full(6, .06), .004)
    assert result.min() > .025


def test_status_for_a_failed_start_needs_no_feedback(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(RebotArm, "connect", lambda *_: pytest.fail("Unexpected device access"))
    ctrl = drawing.DrawingController(RebotArm("rebotarm_rs.yaml", rate=250))
    args = drawing.options("rectangle", ["--arm", "rs"])
    args.log_csv = tmp_path / "unstarted.csv"
    drawing.save_status(ctrl, args, RuntimeError("setup interrupted"))
    status = json.loads(args.log_csv.with_suffix(".status.json").read_text())
    assert status["result"] == "error" and status["reason"] == "setup interrupted"
    assert status["step"] == "START" and status["rate_hz"] == 250


def test_checked_square_reuses_the_identical_polynomials_only_in_this_session(monkeypatch):
    monkeypatch.setattr(RebotArm, "connect", lambda *_: pytest.fail("Unexpected device access"))
    args = drawing.options("rectangle", ["--arm", "rs", "--policyik-full"])
    steps = list(rectangle_steps(args))
    ctrl = drawing.DrawingController(RebotArm("rebotarm_rs.yaml", rate=250.),
                                     limits=drawing.MotionLimits(velocity=np.deg2rad(40.)))
    ctrl.preview(steps, reuse=True)
    ctrl._running = True
    original = drawing._PlanningOnly(ctrl._planner, np.zeros(6), 0.)
    for step in steps:
        step.submit(original)
        assert ctrl.submit_step(step)
        path = ctrl._stream.path
        assert path is ctrl._prepared_steps[step]
        for key in ("controls", "widths", "times", "peaks", "speed_limit", "goal"):
            np.testing.assert_array_equal(getattr(path, key), getattr(original.path, key))
        if step.line_from is not None:
            assert len(path.widths) == 100
        # Only inspect independent, stationary planner inputs.
        ctrl._stream.ref = original.ref
        ctrl._stream.path = None
        ctrl._moving = False
    limits = (np.minimum(.5, ctrl._limits[0]), *ctrl._limits[1:])
    parking = drawing.parking_pose("rs", .01)
    assert ctrl._plan_home(ctrl._planner, original.ref, parking, limits) is ctrl._prepared_home
    assert ctrl.reused_paths == 11
    slower = (.5 * limits[0], *limits[1:])
    assert ctrl._plan_home(ctrl._planner, original.ref, parking, slower) is not ctrl._prepared_home
    assert ctrl._plan_home(ctrl._planner, original.ref, parking * .5, limits) is not ctrl._prepared_home
    # Returning to FRONT_START in cycle 2 no longer starts at zero.
    assert ctrl.submit_step(steps[0])
    assert ctrl._stream.path is not ctrl._prepared_steps[steps[0]]
    np.testing.assert_array_equal(ctrl._stream.path.controls[0, 0], original.ref.q)
    ctrl._reset(np.zeros(6))
    assert not ctrl._prepared_steps and ctrl._prepared_home is None


def test_failed_preview_cannot_publish_a_partial_cache():
    from dataclasses import replace
    args = drawing.options("rectangle", ["--arm", "rs", "--policyik-full"])
    first, second, *_ = rectangle_steps(args)
    ctrl = drawing.DrawingController(RebotArm("rebotarm_rs.yaml", rate=250.))
    ctrl.preview([first], home=False, reuse=True)
    assert first in ctrl._prepared_steps
    wrong = replace(second, xyz=(99., .1, .3))
    with pytest.raises(ValueError, match="FRONT_E1"):
        ctrl.preview([first, wrong], reuse=True)
    assert not ctrl._prepared_steps and ctrl._prepared_home is None


def test_split_log_drain_keeps_corner_summary_and_boundary_ticks():
    ctrl = drawing.DrawingController(RebotArm("rebotarm_rs.yaml", rate=250.))
    step = list(rectangle_steps(drawing.options("rectangle", ["--arm", "rs"])))[1]
    ctrl._running = True
    assert ctrl.follow_joint_trajectory([np.zeros(6)])
    files = [io.StringIO(), io.StringIO()]
    whole, split = [drawing.Recorder(ctrl, None, f) for f in files]
    for log in (whole, split):
        log.step = step
        log.tick(ctrl, .004)
    ctrl._stream.phase = ctrl._stream.path.duration
    for log in (whole, split):
        log.tick(ctrl, .004)
    split.write_batch()
    assert not split.rows
    ctrl._stream.path = None
    ctrl._stream.dwell = .16
    for log in (whole, split):
        log.tick(ctrl, .16)
        log.tick(ctrl, .02)
    actual = split.flush()
    assert actual == whole.flush() and "0.16 s" in actual
    assert files[0].getvalue() == files[1].getvalue()
    samples = list(csv.DictReader(io.StringIO(files[0].getvalue())))
    assert [r["step"] for r in samples] == [step.name, step.name, "HOLD", "HOLD"]
    assert [float(r["phase"]) for r in samples] == [0., 1., 1., 1.]
    assert not split.flush()
