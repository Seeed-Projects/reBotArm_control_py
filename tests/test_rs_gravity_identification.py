"""Offline regression tests. Never open a physical CAN channel."""
import importlib
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pinocchio as pin
import pytest

from example import rs_hopcan
from reBotArm_control_py.dynamics.static_rs import (
    RS_BASES, STATIC_RS_FITS, load_custom_rs_gravity, load_rs_static_gravity,
)
from reBotArm_control_py.dynamics.rs_urdf import load_rs_urdf

cal = importlib.import_module("example.13_rs_gravity_identification")
BUILTIN = cal.ROOT / "urdf/RS/identified"


@pytest.fixture
def model():
    return cal.load_identified_rs_model(cal.load_robot_model(cal.load_cfg("rebotarm_rs.yaml")["urdf_path"]))


def pair(row, gravity):
    q = np.array([float(row["q_" + name]) for name in cal.JOINTS])
    return np.array([np.r_[int(row["pose_id"]) * 2 + s, q, gravity(q) + s * .03, np.full(6, s)]
                     for s in (-1, 1)])


def test_hopcan_static_approaches_and_return_are_mesh_clear():
    import yaml
    from reBotArm_control_py.trajectory.collision import CollisionChecker

    # Mirror the shipped RS collector's two 0.10 rad approaches and its
    # 0.06 rad approach margin.
    config = yaml.safe_load((cal.UPSTREAM/"config/rebotRS.yaml").read_text())["joints"][:6]
    low = np.array([j["posmin"] for j in config]) + .06
    high = np.array([j["posmax"] for j in config]) - .06
    guard = CollisionChecker(cal.load_cfg("rebotarm_rs.yaml")["urdf_path"])
    for name, rows in cal.read_routes().items():
        last = np.zeros(6)
        for row in rows:
            q = np.array([float(row["q_" + joint]) for joint in cal.JOINTS])
            for sign in (1., -1.):
                pre = np.clip(q + sign * .10, low, high)
                if row is rows[0] and sign == 1.:
                    assert int(row["order"]) == min(int(r["order"]) for r in rows)
                    np.testing.assert_array_equal(pre, q + .10)
                assert np.all((pre - q) * sign >= .03)
                assert guard.edge_clear(last, pre), (name, row["order"], sign)
                assert guard.edge_clear(pre, q), (name, row["order"], sign)
                last = q
        assert guard.edge_clear(last, np.zeros(6)), name


def test_targets_and_hopcan_fit(tmp_path, model):
    routes = cal.read_routes()
    assert list(routes) == ["base1"]
    rows = routes["base1"]
    assert [int(r["order"]) for r in rows] == list(range(100))
    assert [int(r["pose_id"]) for r in rows] == list(range(1, 101))
    targets = {int(r["pose_id"]): r for r in rows}
    assert set(targets) == cal.TARGETS
    assert len({tuple(float(r[k]) for k in cal.PLAN_HEADER[2:]) for r in rows}) == 100
    # Synthesize measurements from the actual fixed-gripper CAD, independently
    # of the SDK's legacy 121-pose calibration and the export template.
    nominal = pin.buildModelFromUrdf(str(cal.UPSTREAM / rs_hopcan.RS_URDF))
    data = nominal.createData()

    def gravity(q):
        return pin.computeGeneralizedGravity(nominal, data, q).copy()

    inputs = np.array([pair(targets[k], gravity) for k in sorted(targets)])
    output = tmp_path / "own.npz"
    cal.fit(inputs, tmp_path, output, model)
    assert output.with_suffix(".urdf").is_file()
    custom, _ = load_custom_rs_gravity(model, output)
    native = cal.load_robot_model(cal.load_cfg("rebotarm_rs.yaml")["urdf_path"])
    restored, from_xml, kind, _ = load_rs_urdf(native, output.with_suffix(".urdf"))
    assert kind == "static"
    np.testing.assert_array_equal(restored.armature, np.zeros(6))
    for q in inputs[:, 0, 1:7]:
        np.testing.assert_allclose(custom(q), gravity(q), atol=1e-7)
        np.testing.assert_allclose(from_xml(q), gravity(q), atol=1e-7)
    assert (tmp_path / "comparison.csv").is_file()


@pytest.mark.parametrize("indices", sorted(RS_BASES))
def test_step_fit_recognized_even_with_legacy_qr_pivots(tmp_path, model, indices):
    import xml.etree.ElementTree as ET

    nominal = pin.buildModelFromUrdf(str(cal.UPSTREAM / rs_hopcan.RS_URDF))
    index = np.array(indices[::-1])
    cad = np.concatenate([body.toDynamicParameters()[:4] for body in nominal.inertias[1:]])
    weights = np.linspace(.01, .02, 10)
    bias = np.array([0., 0., 1., 1., 0., 0.])
    path = tmp_path / "step.npz"
    np.savez(path, joint_names=cal.JOINTS, data_source="hardware_static", param_mode="base",
             idx_f=np.array([], dtype=int), idx_g=index, has_offset=True, offset=bias,
             pi_true_b=np.r_[cad[index], np.zeros(6)], pi_hat=np.r_[weights, bias])
    urdf = path.with_suffix(".urdf")
    cal.publish(model, path, urdf, cal.ENV)
    root = ET.parse(urdf)
    assert root.find("rebot_identification").get("static_frame") == "step"
    assert not root.findall(".//mesh")
    native = cal.load_robot_model(cal.load_cfg("rebotarm_rs.yaml")["urdf_path"])
    _, from_xml, _, _ = load_rs_urdf(native, urdf)
    from_npz, _ = load_custom_rs_gravity(model, path)
    q = np.array([.1, .8, 1.1, -.4, .3, -.2])
    y = pin.computeJointTorqueRegressor(nominal, nominal.createData(), q, np.zeros(6), np.zeros(6))
    expected = y[:, 10 * (index // 4) + index % 4] @ weights + bias
    for gravity in (from_xml, from_npz):
        np.testing.assert_allclose(gravity(q), expected, atol=1e-12, rtol=0)


def test_missing_pair_stops_after_one_pass_and_resume_finishes(monkeypatch, tmp_path, model):
    routes = cal.read_routes()
    gravity = load_rs_static_gravity(model, "static-121")
    attempts = []
    skipped = int(routes["base1"][1]["pose_id"])
    assert skipped and not any(int(row["pose_id"]) == skipped for name, rows in routes.items()
                               if name != "base1" for row in rows)

    def fake_run(channel, folder, rows):
        attempts.append(rows[0]["route"])
        events, pairs = [], []
        for k, row in enumerate(rows):
            if int(row["pose_id"]) == skipped and len(attempts) == 1:
                events.append(f"k={k:03} dir=-1 目标未稳定，跳过整对")
            else:
                events.append(f"k={k:03} 成对写入")
                pairs.append(pair(row, gravity))
        events.extend([f"[采集] 完成 {len(pairs)} 个位姿", "finish"])
        (folder / "collector.log").write_text("\n".join(events))
        cal.save_pairs(folder / "raw.csv", pairs)

    monkeypatch.setattr(cal, "run_collector", fake_run)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    prompt = Mock(return_value="START")
    monkeypatch.setattr("builtins.input", prompt)
    with pytest.raises(RuntimeError, match="缺少姿态"):
        cal.collect("fake", tmp_path, routes, False)
    assert attempts == ["base1"]
    assert cal.read_pairs(tmp_path / "merged.csv").shape == (99, 2, 19)
    prompt.assert_called_once()
    assert (tmp_path / "missing.txt").read_text() == str(skipped)
    attempts_before = len(attempts)
    with pytest.raises(ValueError, match="通道"):
        cal.collect("other", tmp_path, routes, True)
    result = cal.collect("fake", tmp_path, routes, True)
    assert prompt.call_count == 2
    assert attempts[attempts_before:] == ["base1"]
    assert (tmp_path / "missing.txt").read_text() == ""
    assert result.shape == (100, 2, 19)
    np.testing.assert_array_equal(result[:, 0, 0], 2 * np.arange(1, 101) - 1)
    np.testing.assert_array_equal(cal.collect("fake", tmp_path, routes, True), result)
    assert prompt.call_count == 2


def test_legacy_session_never_starts_new_route(tmp_path, monkeypatch):
    old = "aa72da38df271a8805f22b0bfe25bf46139f95fccb53afdf71147922801c001e"
    (tmp_path / "session.txt").write_text(old + " fake")
    monkeypatch.setattr(cal, "run_collector", lambda *_: pytest.fail("started a second plan"))
    with pytest.raises(ValueError, match="路线"):
        cal.collect("fake", tmp_path, cal.read_routes(), True, auto_real=True)


def test_preview_and_pause_never_connect(tmp_path, monkeypatch):
    monkeypatch.setattr(cal, "run_collector", lambda *_: pytest.fail("attempted connection"))
    monkeypatch.setattr(sys, "argv", ["13"])
    assert cal.main() == 0
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(RuntimeError, match="暂停"):
        cal.collect("fake", tmp_path, cal.read_routes(), False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "")
    with pytest.raises(RuntimeError, match="暂停"):
        cal.collect("fake", tmp_path, cal.read_routes(), True)


def test_automatic_batches_stop_on_error(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "START")
    launch = Mock(side_effect=RuntimeError("本批中断"))
    monkeypatch.setattr(cal, "run_collector", launch)
    with pytest.raises(RuntimeError, match="本批中断"):
        cal.collect("fake", tmp_path, cal.read_routes(), False)
    launch.assert_called_once()
    assert not list(tmp_path.glob("*/complete"))


def test_postcheck_failure_saves_pairs_but_never_launches_next_batch(tmp_path, monkeypatch):
    import csv
    from unittest.mock import MagicMock

    routes = cal.read_routes()
    child = MagicMock()
    child.__enter__.return_value = child
    child.wait.return_value = 0
    checked = Mock(side_effect=[24., cal.RestCheckFailed("J7（夹爪）波动过大")])
    monkeypatch.setattr(cal, "check_disabled", checked)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "START")

    def launch(cmd, **kw):
        dest = cal.Path(cmd[cmd.index("--out") + 1])
        rows = routes["base1"]
        cal.save_pairs(dest, [pair(r, lambda _: np.zeros(6)) for r in rows])
        events = [f"k={i:03d} 成对写入" for i in range(len(rows))]
        events += ["[采集] 完成 100 个位姿（200 条记录，严格成对）", "finish"]
        kw["stdout"].write(("\n".join(events) + "\n").encode())
        return child

    start = Mock(side_effect=launch)
    monkeypatch.setattr(subprocess, "Popen", start)
    with pytest.raises(cal.BatchRestCheckFailed, match="J7"):
        cal.collect("fake", tmp_path, routes, False)
    start.assert_called_once()
    assert checked.call_count == 2 and not list(tmp_path.glob("*/complete"))
    folder = next(tmp_path.glob("*_base1"))
    assert (folder / "samples_only.json").is_file()
    assert cal.read_pairs(tmp_path / "merged.csv").shape == (100, 2, 19)
    assert (tmp_path / "missing.txt").read_text() == ""

    monkeypatch.setattr(sys, "argv", ["13", "--channel", "fake", "--resume", str(tmp_path), "--dry-run"])
    assert cal.main() == 0
    assert checked.call_count == 2
    # A completed 100-pair static stage never asks for another physical batch.
    restored = cal.collect("fake", tmp_path, routes, True)
    assert restored.shape == (100, 2, 19)
    start.assert_called_once()
    assert checked.call_count == 2 and len(list(tmp_path.glob("*_base1"))) == 1
    changed = cal.read_pairs(folder / "raw.csv")
    changed[1, 0, 7] += .01  # same number and order of pairs, different torque
    cal.save_pairs(folder / "raw.csv", changed)
    with pytest.raises(ValueError, match="保存的记录"):
        cal.resume_samples("fake", tmp_path, routes)
    with (folder / "plan.csv").open("w", newline="") as stream:
        csv.writer(stream).writerow(cal.PLAN_HEADER)
    with pytest.raises(ValueError, match="plan.csv"):
        cal.resume_samples("fake", tmp_path, routes)


def test_no_recovery_for_unmarked_or_failed_collectors(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    (tmp_path / "session.txt").write_text(cal.PLAN_DIGEST + " fake")
    folder = tmp_path / "batch_base1"
    folder.mkdir()
    child = MagicMock()
    child.__enter__.return_value = child
    child.wait.return_value = 1
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=child))
    monkeypatch.setattr(cal, "check_disabled", Mock(side_effect=[25., cal.RestCheckFailed("未复位")]))
    with pytest.raises(cal.RestCheckFailed) as error:
        cal.run_collector("fake", folder, cal.read_routes()["base1"])
    assert not isinstance(error.value, cal.BatchRestCheckFailed)
    assert cal.resume_samples("fake", tmp_path, cal.read_routes()) == {}
    assert not (folder / "samples_only.json").exists()


def test_rest_check_reports_only_moving_axes():
    history = np.zeros((10, 7))
    history[:, 1] = -4.999
    history[0, 6] = .249
    cal.check_rest(history)
    history[:, 1] = -5.
    history[0, 6] = .25
    with pytest.raises(cal.RestCheckFailed) as problem:
        cal.check_rest(history)
    message = str(problem.value)
    assert "J2" not in message
    assert "J7（夹爪）" in message and "0.2500°" in message and "J3" not in message


@pytest.mark.parametrize("angle,span", [(5., 0.), (5.0099, .022), (5.0759, 0.), (5.6252, 0.)])
def test_stationary_offsets_do_not_trigger_a_zero_window(angle, span):
    history = np.full((10, 7), angle)
    history[0, 6] -= span
    cal.check_rest(history)


def test_unsettled_gripper_stops_without_prompt_or_restart(monkeypatch, tmp_path):
    history = np.zeros((10, 7))
    history[0, 6] = .25
    check = Mock(side_effect=lambda channel, **kwargs: cal.check_rest(history))
    monkeypatch.setattr(cal, "check_disabled", check)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("retry prompt"))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("started after failed check"))
    with pytest.raises(cal.RestCheckFailed, match="J7"):
        cal.collect("fake", tmp_path, cal.read_routes(), False, auto_real=True)
    assert check.call_count == 1 and check.call_args.args == ("fake",)
    assert not list(tmp_path.glob("*/collector.log"))


@pytest.mark.parametrize("other", [[], ["--dry-run", "--all"], ["--check-disabled"], ["--dynamic"],
                                   ["--fit", "test.csv"], ["--export-urdf"]])
def test_auto_real_requires_explicit_all_and_excludes_offline_actions(monkeypatch, other):
    monkeypatch.setattr(sys, "argv", ["13", "--auto-real", *other])
    with pytest.raises(SystemExit) as error:
        cal.parse_args()
    assert error.value.code == 2


def test_auto_real_requires_local_terminal_before_connection(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["13", "--all", "--auto-real"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(cal, "read_routes", lambda: pytest.fail("entered automatic run"))
    assert cal.main() == 1


def disabled_feedback(monkeypatch, angle, temp, *, arm=None):
    from types import SimpleNamespace
    import motorbridge

    positions = [0.] * 6 if arm is None else list(arm)
    positions.append(angle)
    bus = Mock(spec_set=["add_robstride_motor", "close"])
    motors = []
    for i in range(1, 8):
        motor = Mock(spec_set=["robstride_set_active_report", "get_state_snapshot", "robstride_get_fault_report"])
        state = SimpleNamespace(status_code=0, arbitration_id=i * 256 + 253, fault_code=0,
                                pos=np.radians(positions[i - 1]), vel=0., torq=0., t_mos=temp)
        motor.get_state_snapshot.side_effect = [
            SimpleNamespace(state=state, feedback_sequence=k, feedback_age_s=.01) for k in range(20)]
        motor.robstride_get_fault_report.return_value = (0, 0)
        motors.append(motor)
    bus.add_robstride_motor.side_effect = motors
    connect = Mock(return_value=bus)
    monkeypatch.setattr(motorbridge, "Controller", connect)
    monkeypatch.setattr(cal.time, "sleep", lambda _: None)
    return connect, bus, motors


@pytest.mark.parametrize("angle,temp,exit_code", [
    (5.6252, 25., 0), (-5.6252, 25., 0), (4.99, 25., 0), (0., 60., 1),
])
def test_standalone_check_only_requests_feedback(monkeypatch, capsys, angle, temp, exit_code):
    from unittest.mock import call

    connect, bus, motors = disabled_feedback(monkeypatch, angle, temp)
    monkeypatch.setattr(cal, "read_routes", lambda: pytest.fail("entered collection"))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("launched a child"))
    monkeypatch.setattr(sys, "argv", ["13", "--check-disabled", "--channel", "mock"])
    assert cal.main() == exit_code
    out, err = capsys.readouterr()
    assert f"J7（夹爪） 末次 {angle:+.4f}°" in out and "波动 0.0000°" in out
    assert out.count("末次") == 7
    if temp >= 60.:
        assert "最高温度" in err
    assert ("本次失能检查通过" in out) == (exit_code == 0)
    connect.assert_called_once_with("mock")
    bus.close.assert_called_once()
    for motor in motors:
        assert motor.robstride_set_active_report.call_args_list == [call(True), call(False)]


def test_measured_approach_uses_six_axes_and_stops_before_collision(monkeypatch, tmp_path):
    from reBotArm_control_py.trajectory import collision

    posture = [-2.44, -.18, .2, .02, .7, -.09]
    _, bus, _ = disabled_feedback(monkeypatch, 5.0099, 39., arm=posture)
    guard = Mock()
    guard.edge_clear.return_value = False
    monkeypatch.setattr(collision, "CollisionChecker", lambda path: guard)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("launched after collision"))
    rows = cal.read_routes()["base1"]
    with pytest.raises(RuntimeError, match="模型碰撞"):
        cal.run_collector("mock", tmp_path, rows)
    start, end = guard.edge_clear.call_args.args
    np.testing.assert_allclose(start, np.radians(posture))
    np.testing.assert_allclose(end, np.array([float(rows[0]["q_"+j]) for j in cal.JOINTS]) + .10)
    bus.close.assert_called_once()


def test_last_reported_start_is_clear_for_static_and_dynamic(monkeypatch):
    for entry in (np.zeros(6), np.array([float(cal.read_routes()["base1"][0]["q_" + j])
                                        for j in cal.JOINTS]) + .10):
        disabled_feedback(monkeypatch, 5.0099, 39., arm=[-2.44, -.18, .2, .02, .7, -.09])
        assert cal.check_disabled("mock", entry=entry) == 39.


@pytest.mark.parametrize("other", [
    ["--dry-run"], ["--resume", "session"], ["--output", "target.urdf"], ["--static"],
    ["--dynamic"], ["--all"], ["--fit", "data.csv"], ["--export-urdf"],
])
def test_standalone_check_rejects_other_modes_before_can(monkeypatch, other):
    monkeypatch.setattr(cal, "check_disabled", lambda *a, **kw: pytest.fail("connected"))
    monkeypatch.setattr(sys, "argv", ["13", "--check-disabled", *other])
    with pytest.raises(SystemExit) as error:
        cal.main()
    assert error.value.code == 2


def test_cooldown_checks_again_and_stops_on_fault_or_timeout(monkeypatch):
    check = Mock(side_effect=[68, 60, 59, 64, RuntimeError("反馈异常"), 65, 62])
    sleep = Mock()
    monkeypatch.setattr(cal, "check_disabled", check)
    monkeypatch.setattr(cal.time, "sleep", sleep)
    cal.wait_until_ready("fake")
    assert check.call_count == 3 and sleep.call_count == 2
    with pytest.raises(RuntimeError, match="反馈异常"):
        cal.wait_until_ready("fake")
    monkeypatch.setattr(cal.time, "monotonic", Mock(side_effect=[0, 1, 601]))
    with pytest.raises(RuntimeError, match="冷却等待超时"):
        cal.wait_until_ready("fake")


def test_interrupted_log_even_with_finish_is_not_completed(tmp_path):
    cal.save_pairs(tmp_path / "raw.csv", [])
    (tmp_path / "collector.log").write_text("[采集] 收到 Ctrl+C，准备回零...\nfinish\n")
    with pytest.raises(ValueError, match="未完成"):
        cal.accept_batch(cal.read_routes()["base1"], tmp_path, {})


def test_invalid_data_never_reaches_fitter(tmp_path, model, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: pytest.fail("unexpected fit"))
    inputs = np.array([pair(cal.read_routes()["base1"][1], load_rs_static_gravity(model, "static-121"))])
    with pytest.raises(ValueError, match="覆盖不足"):
        cal.fit(inputs, tmp_path, tmp_path / "fit.npz", model)
    inputs[0, 0, 1] += .08
    with pytest.raises(ValueError, match="角差"):
        cal.fit(inputs, tmp_path, tmp_path / "fit.npz", model)
    inputs[0, 0, -1] = 1
    cal.save_pairs(tmp_path / "bad.csv", inputs)
    with pytest.raises(ValueError, match="顺序"):
        cal.read_pairs(tmp_path / "bad.csv")


@pytest.mark.parametrize("variant", list(STATIC_RS_FITS))
def test_custom_respects_pivot_order_and_bias(variant, model):
    filename, digest = STATIC_RS_FITS[variant]
    custom, identity = load_custom_rs_gravity(model, BUILTIN / filename)
    assert identity == digest
    q = np.radians([1.8, 25., 82., -29.5, 5., -1.45])
    np.testing.assert_array_equal(custom(q), load_rs_static_gravity(model, variant)(q))


@pytest.mark.parametrize("key,value", [
    ("pi_true_b", np.ones(16)), ("offset", np.zeros(6)), ("idx_g", np.zeros(10, dtype=int)),
    ("pi_hat", np.full(16, np.nan)), ("joint_names", np.arange(6)), ("data_source", "simulation"),
])
def test_reject_invalid_custom_npz(key, value, tmp_path, model):
    with np.load(BUILTIN / "rs_static_121.npz") as original:
        params = dict(original)
    params[key] = value
    bad = tmp_path / "bad.npz"
    np.savez(bad, **params)
    with pytest.raises(ValueError):
        load_custom_rs_gravity(model, bad)


@pytest.mark.parametrize("script", ["11_rs_hand_guided_damping.py", "12_rs_cartesian_impedance.py"])
def test_example_cli_bundled_custom_and_conflict(script):
    cmd = [sys.executable, str(cal.ROOT / "example" / script), "--dry-run"]
    custom = ["--gravity-npz", str(BUILTIN / "rs_static_112.npz")]
    bundled = BUILTIN / "ReBot_Arm_RS_121.urdf"
    default = subprocess.check_output(cmd + ["--urdf", str(bundled)], text=True)
    assert str(bundled) in default and "urdf-static-" in default
    legacy = subprocess.check_output(cmd + ["--gravity-model", "static-121"], text=True)
    assert "rs_static_121.npz" in legacy
    assert default.split("零位重力前馈 ")[1] == legacy.split("零位重力前馈 ")[1]
    assert "custom-281fde8058a4" in subprocess.check_output(cmd + custom, text=True)
    assert subprocess.run(cmd + custom + ["--gravity-model", "static-121"], capture_output=True).returncode == 2


def test_collector_arguments_and_postcheck_on_failure(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    calls = []
    monkeypatch.setattr(cal, "check_disabled", lambda channel, **kw: calls.append(channel) or 25)
    child = MagicMock()
    child.__enter__.return_value = child
    child.wait.return_value = 1
    launch = MagicMock(return_value=child)
    monkeypatch.setattr(subprocess, "Popen", launch)
    with pytest.raises(RuntimeError, match="异常退出"):
        cal.run_collector("fake", tmp_path, cal.read_routes()["base1"])
    assert calls == ["fake", "fake"]
    cmd = launch.call_args.args[0]
    assert cmd[1] == "src/rebot_arm_collect_data.py"
    assert "--max-poses" not in cmd and "--vmax" not in cmd
    assert (tmp_path / "plan.csv").read_bytes() == cal.PLAN.read_bytes()
    assert len((tmp_path / "plan.csv").read_text().splitlines()) == 101


def test_precheck_requires_fresh_disabled_feedback_including_gripper(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    import motorbridge

    controller = MagicMock()
    motors = [MagicMock() for _ in range(7)]
    for i, motor in enumerate(motors, 1):
        state = SimpleNamespace(status_code=int(i == 7), arbitration_id=i * 256 + 253,
                                fault_code=0, pos=0, vel=0, torq=0, t_mos=25)
        motor.get_state_snapshot.side_effect = [
            SimpleNamespace(state=state, feedback_sequence=k, feedback_age_s=.01) for k in (1, 2)]
        motor.robstride_get_fault_report.return_value = (0, 0)
    controller.add_robstride_motor.side_effect = motors
    monkeypatch.setattr(motorbridge, "Controller", lambda _: controller)
    with pytest.raises(RuntimeError, match="J7"):
        cal.check_disabled("mock")
    controller.enable_all.assert_not_called()
    controller.close.assert_called_once()
    for motor in motors:
        motor.robstride_set_active_report.assert_called_with(False)
