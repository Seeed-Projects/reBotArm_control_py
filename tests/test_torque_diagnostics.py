"""Offline exercise of the two case 13 and 14 entry points, including partial startup."""
import csv
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import numpy as np
from motorbridge import MotorState, MotorStateSnapshot

from tools.diagnostics import torque_diagnostics as diag


class Drive:
    def __init__(self, joint):
        self.joint = joint
        self.rs = joint.vendor == "robstride"
        self.report = False
        self.status = 0
        self.sequence = 0
        self.torque = 0.
        self.position = 0.
        self.temperature = 32.
        self.stale = False
        self.commands = []
        self.disable = Mock(side_effect=self.stop)
        self.ensure_mode = Mock()

    def stop(self):
        self.status = 0

    def enable(self):
        self.status = 2 if self.rs else 1

    def robstride_set_active_report(self, enabled):
        self.report = enabled

    def robstride_get_fault_report(self):
        return 0, 0

    def robstride_get_param_f32_host_id(self, register, host_id, timeout):
        assert host_id == self.joint.feedback_id and 0 < timeout <= 30
        return {0x7019: self.position, 0x701A: .15}[register]

    def request_feedback(self):
        if not self.stale:
            self.sequence += 1

    def get_state_snapshot(self):
        diag.time.sleep(.00005)
        ident = self.joint.motor_id
        arbitration = self.joint.feedback_id
        if self.rs:
            arbitration |= (ident << 8) | (self.status << 22) | (2 << 24)
            if self.report:
                self.request_feedback()
        state = MotorState(ident, arbitration, self.status, self.position, 0., self.torque + .025, self.temperature, 35.)
        return MotorStateSnapshot(state, 0., self.sequence)

    def send_mit(self, pos, vel, kp, kd, tau):
        assert self.status and (pos, vel, kp, kd) == (0., 0., 0., 0.)
        self.torque = tau
        self.commands.append(tau)


@pytest.fixture(params=["rs", "dm"])
def rig(request, monkeypatch, tmp_path):
    hardware = request.param
    cfg = diag.load_cfg(f"rebotarm_{hardware}.yaml")
    drives = [Drive(j) for j in cfg["joints"][:6]]
    bus = Mock()
    bus.add_robstride_motor.side_effect = bus.add_damiao_motor.side_effect = drives
    factory = Mock(return_value=bus)
    factory.from_dm_serial.return_value = bus
    monkeypatch.setattr(diag, "Controller", factory)
    clock = SimpleNamespace(now=100.)
    clock.monotonic = lambda: clock.now
    clock.sleep = lambda dt: setattr(clock, "now", clock.now + dt)
    monkeypatch.setattr(diag, "time", clock)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    script = Path(diag.__file__).with_name(f"{hardware}_torque_diagnostics.py")
    output = tmp_path / "telemetry.csv"

    def run(*options):
        monkeypatch.setattr(sys, "argv", [str(script), "--duration", "1", "--output", str(output), *options])
        with pytest.raises(SystemExit) as exc:
            runpy.run_path(str(script), run_name="__main__")
        return exc.value.code

    return SimpleNamespace(drives=drives, run=run, output=output, bus=bus, factory=factory, hardware=hardware)


def test_baseline_does_not_drive(rig):
    assert rig.run("--dry-run", "--gravity") == 0
    assert not rig.factory.mock_calls and not rig.output.exists()
    assert rig.run() == 0
    for motor in rig.drives:
        assert not motor.commands and not motor.report
        motor.ensure_mode.assert_not_called()
        motor.disable.assert_not_called()
    with rig.output.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) >= 50 * 6
    assert all(r["phase"] == "baseline" and not r["command_nm"] and not r["residual_nm"] for r in rows)
    assert all(r["iq_filtered_a"] == ("0.15" if rig.hardware == "rs" else "") for r in rows)
    assert rig.run("--gravity") == 1
    rig.bus.close.assert_called_once()


def test_combined_acquisition_matches_previous_command(rig):
    assert rig.run("--gravity") == 0
    with rig.output.open() as file:
        rows = list(csv.DictReader(file))
    assert {r["phase"] for r in rows} == {"baseline", "ramp_up", "settling", "gravity", "ramp_down"}
    for row in rows:
        if row["residual_nm"]:
            assert float(row["received_s"]) <= float(row["sent_s"])
            assert float(row["residual_nm"]) == pytest.approx(.025)
    assert any(r["phase"] == "gravity" and r["residual_nm"] for r in rows)
    assert max(map(abs, rig.drives[2].commands)) > 1.
    for motor in rig.drives:
        assert motor.commands[-1] == 0. and not motor.report
        motor.disable.assert_called_once()
    rig.bus.close.assert_called_once()


@pytest.mark.parametrize("rig", ["rs"], indirect=True)
@pytest.mark.parametrize("variant", ["static", "static-no-offset", "dynamics"])
def test_rs_wrist_down_matches_hand_guidance_gravity(rig, variant):
    q = np.deg2rad([0., 30., 30., -10., 0., 0.])
    for motor, position in zip(rig.drives, q):
        motor.position = position
    option = [] if variant == "static" else ["--gravity-model", variant]
    assert rig.run("--gravity", *option) == 0
    with rig.output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert {row["gravity_model"] for row in rows} == {variant}
    model = diag.load_identified_rs_model(diag.load_robot_model(diag.load_cfg("rebotarm_rs.yaml")["urdf_path"]))
    if variant == "dynamics":
        expected = diag.checked_feedforward(model, model.createData(), q, np.zeros(6))
    else:
        expected = diag.load_rs_static_gravity(model, variant)(q)
        assert {row["gravity_file"] for row in rows} == {diag.STATIC_RS_FITS[variant][0]}
    actual = [float(r["command_nm"]) for r in rows if r["phase"] == "gravity"]
    np.testing.assert_allclose(actual[:6], expected, atol=1e-10)


@pytest.mark.parametrize("rig", ["dm"], indirect=True)
def test_dm_rejects_rs_gravity_options(rig, survey):
    assert rig.run("--gravity-model", "static") == 2
    assert survey.run("--auto", "--gravity-model", "static") == 2
    assert not rig.factory.mock_calls


@pytest.mark.parametrize("rig", ["rs"], indirect=True)
def test_invalid_rs_parameters_never_open_bus(rig, survey, monkeypatch):
    def fail(*args):
        raise ValueError("invalid calibration")

    monkeypatch.setattr(diag, "load_rs_static_gravity", fail)
    assert rig.run("--gravity") == 2
    assert survey.run("--auto") == 1
    assert not rig.factory.mock_calls


def test_startup_travel_does_not_abort_or_bias_static_statistics(rig):
    drive = rig.drives[3]
    send = drive.send_mit

    def settle(*args):
        send(*args)
        # Move at enable and continue through the start of full compensation.
        drive.position = np.deg2rad(min(4., .7 + .05 * len(drive.commands)))

    drive.send_mit = settle
    assert rig.run("--gravity") == 0
    with rig.output.open() as file:
        rows = [r for r in csv.DictReader(file) if r["joint"] == "joint4"]
    moving = [r for r in rows if r["phase"] == "settling"]
    stable = [r for r in rows if r["phase"] == "gravity"]
    assert moving and stable
    assert np.degrees(float(moving[0]["position_rad"])) > 3.
    assert all(float(r["position_rad"]) == pytest.approx(np.deg2rad(4.)) for r in stable)
    assert float(rows[-1]["sample_s"]) < 5.2
    assert drive.commands[-1] == 0. and all(m.disable.called for m in rig.drives)


def test_continued_drift_cannot_keep_moving_the_reference():
    motion = diag.GravityMotion(np.zeros(6))
    with pytest.raises(RuntimeError, match="相对启动后姿态"):
        for t in np.arange(0., 5., .02):
            assert not motion.update(t, np.full(6, np.deg2rad(2 * t)))


@pytest.mark.parametrize("fault", ["stale", "position", "enabled"])
def test_bad_baseline_aborts_before_mode_switch(rig, fault):
    motor = rig.drives[1]
    if fault == "stale":
        motor.stale = True
    elif fault == "position":
        motor.position = 2122307.25
    else:
        motor.enable()
    assert rig.run("--gravity") == 1
    assert all(not m.commands and not m.ensure_mode.called for m in rig.drives)
    rig.bus.close.assert_called_once()


def test_partial_enable_failure_cleans_up_attempted_axes(rig):
    rig.drives[2].enable = Mock(side_effect=RuntimeError("no ACK"))
    assert rig.run("--gravity") == 1
    assert [m.disable.called for m in rig.drives] == [True] * 3 + [False] * 3
    assert all(not m.status for m in rig.drives)


def test_interrupt_preserves_completed_samples(rig):
    drive = rig.drives[1]
    send = drive.send_mit

    def interrupt(*args):
        if abs(args[-1]) > .05:
            raise KeyboardInterrupt
        send(*args)

    drive.send_mit = interrupt
    assert rig.run("--gravity") == 130
    assert "baseline" in rig.output.read_text()
    assert all(m.disable.called and not m.status for m in rig.drives)


@pytest.mark.parametrize("fault", ["stale", "disabled", "moved", "overheat"])
def test_fault_during_gravity_cancels_without_homing(rig, fault):
    drive = rig.drives[2]
    send = drive.send_mit

    def inject(*args):
        send(*args)
        if abs(args[-1]) > .05:
            if fault == "stale":
                drive.stale = True
            elif fault == "disabled":
                drive.stop()
            elif fault == "moved":
                drive.position = -.07 if rig.hardware == "dm" else .07
            else:
                drive.temperature = 125.

    drive.send_mit = inject
    assert rig.run("--gravity") == 1
    assert all(m.disable.called and not m.status for m in rig.drives)
    assert "ramp_up" in rig.output.read_text()


def test_static_temperature_monitor_does_not_command_motion(rig):
    motors = {drive.joint.name: drive for drive in rig.drives}
    limits = diag.load_cfg(f"rebotarm_{rig.hardware}.yaml")["temperatures"]
    protection = diag.TemperatureProtection([d.joint for d in rig.drives], motors, limits, stationary=True)
    for drive in rig.drives:
        drive.enable()
    protection.armed.update(motors)
    rig.drives[2].temperature = limits.return_zero_c
    protection._check(protection._states(False))
    assert "静态诊断过温失能" in protection.reason
    assert not protection.returning
    assert all(m.disable.called and not m.commands for m in rig.drives)


@pytest.fixture
def survey(rig, monkeypatch, tmp_path):
    from tools.identification import gravity_survey

    monkeypatch.chdir(tmp_path)
    script = Path(gravity_survey.__file__).with_name(f"{rig.hardware}_gravity_survey.py")

    def run(*options):
        monkeypatch.setattr(sys, "argv", [str(script), "--duration", "1", *options])
        with pytest.raises(SystemExit) as exc:
            runpy.run_path(str(script), run_name="__main__")
        return exc.value.code

    model = "static" if rig.hardware == "rs" else "dm_urdf"
    folder = tmp_path / "logs" / "gravity_survey" / rig.hardware / "default" / model
    return SimpleNamespace(run=run, folder=folder, summary=folder / "summary.csv")


def test_survey_offline_and_invalid_args_never_open_bus(survey, rig):
    assert survey.run("--dry-run") == 0
    assert survey.run("--summary") == 0
    assert survey.run("--gravity") == 2
    assert survey.run("--gravity", "--pose", "near_zero", "--summary") == 2
    assert survey.run("--gravity", "--pose", "middle", "--session", "../bad") == 2
    assert not rig.factory.mock_calls
    assert not survey.folder.exists()


def test_survey_collect_and_compare(survey, rig, capsys):
    for j, name in enumerate(["near_zero", "middle", "middle"]):
        if j:
            rig.drives[3].position = .25
            rig.bus.add_robstride_motor.side_effect = rig.bus.add_damiao_motor.side_effect = rig.drives
        assert survey.run("--gravity", "--pose", name) == 0
        assert all(not d.status and not d.report for d in rig.drives)
    with survey.summary.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 18 and len({r["source"] for r in rows}) == 3
    assert {r["gravity_model"] for r in rows} == {survey.folder.name}
    assert all(float(r["residual_nm"]) == pytest.approx(.025) for r in rows)
    assert all(r["iq_filtered_a"] == ("0.15" if rig.hardware == "rs" else "") for r in rows)
    assert all(float(r["stable_s"]) >= .5 for r in rows)
    assert float(rows[9]["settled_deg"]) == pytest.approx(np.degrees(.25))
    with (survey.folder / rows[0]["source"]).open() as stream:
        raw = list(csv.DictReader(stream))
    assert {r["pose"] for r in raw} == {"near_zero"}
    assert {r["gravity_model"] for r in raw} == {survey.folder.name}
    assert all(r["phase"] == "postcheck" and r["state"] == "0" for r in raw[-6:])
    assert all(float(r["command_nm"]) == 0 for r in raw[-12:-6])
    rig.factory.reset_mock()
    capsys.readouterr()
    assert survey.run("--summary") == 0
    assert not rig.factory.mock_calls
    output = capsys.readouterr().out
    assert "near_zero" in output and "middle" in output and "wrist_up" in output
    assert "J3 偏移" in output and "J4 稳态" in output


@pytest.mark.parametrize("rig", ["rs"], indirect=True)
def test_rs_survey_separates_calibrations_and_reads_old_dynamics(survey, rig, capsys):
    assert survey.run("--gravity", "--pose", "wrist_down", "--gravity-model", "dynamics") == 0
    assert not survey.summary.exists()
    session = survey.folder.parent
    (session / "dynamics" / "summary.csv").rename(session / "summary.csv")
    capsys.readouterr()
    assert survey.run("--summary") == 0
    assert "尚无有效记录" in capsys.readouterr().out
    assert survey.run("--summary", "--gravity-model", "dynamics") == 0
    assert "旧版汇总" in capsys.readouterr().out


@pytest.mark.parametrize("fault", ["interrupt", "disable", "unstable"])
def test_survey_does_not_count_unusable_runs(rig, survey, fault):
    drive = rig.drives[3]
    send = drive.send_mit
    if fault == "disable":
        drive.disable.side_effect = None  # Returns normally but the drive is still enabled.
    else:
        def inject(*args):
            send(*args)
            if fault == "interrupt":
                raise KeyboardInterrupt
            drive.position = .004 if len(drive.commands) % 2 else 0.
        drive.send_mit = inject
    assert survey.run("--gravity", "--pose", "wrist_up") == (130 if fault == "interrupt" else 1)
    assert not survey.summary.exists()
    assert "baseline" in next(survey.folder.glob("*wrist_up.csv")).read_text()
    rig.bus.close.assert_called_once()
    assert drive.disable.called


def test_survey_selects_longest_continuous_plateau():
    from tools.identification.gravity_survey import stable_batches

    rows = []
    for i in range(100):
        for j in range(6):
            rows.append(dict(phase="settling" if i == 15 else "gravity",
                             residual_nm=None if i == 66 and j == 2 else .1,
                             sample_s=.02 * i))
    longest = stable_batches(rows)
    assert len(longest) == 50
    assert longest[0][0]["sample_s"] == pytest.approx(.32)
    assert longest[-1][0]["sample_s"] == pytest.approx(1.30)


@pytest.fixture
def auto_rig(rig, survey, monkeypatch):
    from tools.identification import gravity_route

    monkeypatch.setattr(gravity_route, "terminal_stop", lambda: None)
    monkeypatch.setattr(gravity_route, "collision_checker", lambda path: lambda q: None)
    monkeypatch.setattr("builtins.input", lambda prompt: "START")

    def follow(motor):
        motor.targets = []

        def mit(pos, vel, kp, kd, torque):
            assert motor.status and vel == 0.
            assert 0 <= kp <= motor.joint.kp and 0 <= kd <= motor.joint.kd
            if kp:
                motor.position = pos
            motor.targets.append(pos)
            motor.torque = torque
            motor.commands.append(torque)
        return mit

    for drive in rig.drives:
        drive.send_mit = follow(drive)
    return survey.folder / "auto"


def test_auto_plan_and_summary_are_offline(rig, survey, auto_rig):
    assert survey.run("--auto", "--dry-run") == 0
    assert survey.run("--auto", "--summary") == 0
    assert survey.run("--auto", "--pose", "reach") == 2
    assert survey.run("--auto", "--count", "1") == 2
    assert survey.run("--gravity", "--count", "2", "--pose", "middle") == 2
    assert not rig.factory.mock_calls and not auto_rig.exists()


@pytest.mark.parametrize("count", [2, 5])
def test_auto_survey_visit_hold_and_reverse(count, rig, survey, auto_rig):
    rig.drives[3].position = np.deg2rad(2.5)
    assert survey.run("--auto", "--count", str(count)) == 0
    assert not survey.summary.exists()
    with (auto_rig / "summary.csv").open() as f:
        stats = list(csv.DictReader(f))
    assert len(stats) == 6 * count
    names = ["near_zero", "middle", "reach", "wrist_up", "wrist_down"][:count]
    assert [r["pose"] for r in stats[::6]] == names
    assert all(float(r["stable_s"]) >= 1. - 1e-6 for r in stats)
    assert all(float(r["feedback_minus_ff_nm"]) == pytest.approx(.025) for r in stats)
    assert all(abs(float(r["shift_deg"])) < 1e-6 for r in stats)
    sign = 1 if rig.hardware == "rs" else -1
    assert float(stats[7]["target_deg"]) == pytest.approx(sign * 10.)
    assert float(stats[8]["target_deg"]) == pytest.approx(sign * 25.)
    with (auto_rig / stats[0]["source"]).open() as f:
        rows = list(csv.DictReader(f))
    if rig.hardware == "rs":
        assert {r["gravity_file"] for r in rows} == {"rs_static_112.npz"}
        model = diag.load_identified_rs_model(diag.load_robot_model(diag.load_cfg("rebotarm_rs.yaml")["urdf_path"]))
        gravity = diag.load_rs_static_gravity(model)
        for i in range(0, len(rows), 6):
            group = rows[i:i + 6]
            if not group[0]["gravity_ff_nm"]:
                continue
            q = np.array([float(r["position_rad"]) for r in group])
            scale = float(group[0]["kp"]) / rig.drives[0].joint.kp
            np.testing.assert_allclose([float(r["gravity_ff_nm"]) for r in group], scale * gravity(q), atol=1e-10)
    assert all(r["phase"] == "postcheck" and r["state"] == "0" for r in rows[-6:])
    assert all(float(r["gravity_ff_nm"]) == 0. for r in rows[-12:-6])
    assert all(float(r["kp"]) > 0 and float(r["kd"]) > 0 for r in rows if r["phase"] == "hold")
    assert not any("residual_nm" in r for r in rows)
    assert all(d.disable.call_count == 1 and not d.status for d in rig.drives)
    assert rig.drives[3].position == pytest.approx(np.deg2rad(2.5))
    for d in rig.drives:
        # Ignore the pre-enable zero-gain frame.
        assert np.max(abs(np.diff(d.targets[1:]))) <= np.deg2rad(8.) * .021
    rig.factory.reset_mock()
    assert survey.run("--auto", "--summary") == 0 and not rig.factory.mock_calls


@pytest.mark.parametrize("case", ["cancel", "wrong_start", "collision", "moved_while_waiting"])
def test_auto_refuses_before_enable(case, rig, survey, auto_rig, monkeypatch):
    from tools.identification import gravity_route
    if case == "cancel":
        monkeypatch.setattr("builtins.input", lambda prompt: "")
    elif case == "wrong_start":
        rig.drives[0].position = np.deg2rad(6.)
    elif case == "moved_while_waiting":
        def confirm(prompt):
            rig.drives[0].position = np.deg2rad(1.)
            return "START"
        monkeypatch.setattr("builtins.input", confirm)
    else:
        def collision(q):
            if abs(q[2]) > .1:
                raise RuntimeError("collision")
        monkeypatch.setattr(gravity_route, "collision_checker", lambda path: collision)
    assert survey.run("--auto") == 1
    assert all(not d.commands and not d.ensure_mode.called for d in rig.drives)
    assert not (auto_rig / "summary.csv").exists()


@pytest.mark.parametrize("case", ["stuck", "interrupt", "stale", "lost_enable", "jump", "disable"])
def test_auto_failure_no_summary(case, rig, survey, auto_rig):
    drive = rig.drives[2]
    original = drive.send_mit

    def fail(*args):
        original(*args)
        if abs(args[0]) > .01:
            if case == "stuck":
                drive.position = 0.
            elif case == "interrupt":
                raise KeyboardInterrupt
            elif case == "stale":
                drive.stale = True
            elif case == "lost_enable":
                drive.stop()
            elif case == "jump":
                drive.position *= 10
    drive.send_mit = fail
    if case == "disable":
        drive.disable.side_effect = None
    assert survey.run("--auto", "--count", "2") == (130 if case == "interrupt" else 1)
    assert not (auto_rig / "summary.csv").exists()
    assert "hold" in next(auto_rig.glob("*_auto.csv")).read_text()
    assert all(d.disable.called for d in rig.drives)
    rig.bus.close.assert_called_once()


def test_auto_q_during_travel_returns_without_finishing_segment(rig, survey, auto_rig, monkeypatch):
    from tools.identification import gravity_route
    joint3 = rig.drives[2]
    monkeypatch.setattr(gravity_route, "terminal_stop", lambda: abs(joint3.position) > .10)
    assert survey.run("--auto") == 1
    assert not (auto_rig / "summary.csv").exists()
    assert .10 < max(np.abs(joint3.targets)) < .11
    assert joint3.position == pytest.approx(0., abs=1e-5)
    assert all(d.disable.called and not d.status for d in rig.drives)
    with next(auto_rig.glob("*_auto.csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert {"return", "return_hold", "ramp_down", "postcheck"} <= {r["phase"] for r in rows}


def test_auto_timeout_returns_when_feedback_is_healthy(rig, survey, auto_rig):
    joint3 = rig.drives[2]
    follow = joint3.send_mit

    def offset(*args):
        follow(*args)
        if abs(args[0]) > .05:
            joint3.position = args[0] * 1.05
    joint3.send_mit = offset
    assert survey.run("--auto", "--count", "2") == 1
    assert not (auto_rig / "summary.csv").exists()
    assert joint3.position == pytest.approx(0., abs=1e-5)
    assert all(d.disable.called and not d.status for d in rig.drives)
    assert "postcheck" in next(auto_rig.glob("*_auto.csv")).read_text()


@pytest.mark.parametrize("case", ["loaded", "too_far", "different_load", "moving"])
def test_auto_final_return_offset_requires_stable_loaded_reference(case, rig, survey, auto_rig, capsys):
    # Startup held about 0.4 degrees above the disabled target. The return
    # settles 1.2 degrees above target, within 1 degree of the loaded reading.
    motor = rig.drives[2]
    follow = motor.send_mit
    sign = 1 if rig.hardware == "rs" else -1
    visited = False

    def simulate(*args):
        nonlocal visited
        follow(*args)
        target = abs(np.degrees(args[0]))
        visited |= target > 20.
        offset = 0. if case == "different_load" else .4
        if visited:
            offset = 1.6 if case == "too_far" else 1.2
            if case == "moving":
                offset += .1 if len(motor.commands) % 2 else -.1
        if args[2]:
            motor.position += sign * np.deg2rad(offset * max(0., 1. - target / 6.))
    motor.send_mit = simulate
    code = survey.run("--auto", "--count", "2")
    output = capsys.readouterr()
    with next(auto_rig.glob("*_auto.csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert all(r["phase"] == "postcheck" and r["state"] == "0" for r in rows[-6:])
    assert all(d.disable.called and not d.status for d in rig.drives)
    phases = {r["phase"] for r in rows}
    if case == "loaded":
        assert code == 0
        assert {"return_offset", "ramp_down"} <= phases
        assert all(float(r["gravity_ff_nm"]) == 0. for r in rows[-12:-6])
        assert "带载起点" in output.out
        assert (auto_rig / "summary.csv").exists()
    else:
        assert code == 1
        assert "返回 near_zero 到位超时" in output.err and "J3" in output.err
        assert "return_offset" not in phases
        assert not (auto_rig / "summary.csv").exists()


def test_bidirectional_offline_and_invalid_options(rig, survey, auto_rig):
    assert survey.run("--bidirectional", "--dry-run") == 0
    assert survey.run("--bidirectional", "--summary") == 0
    for options in [("--repeats", "0"), ("--joint", "1"), ("--auto",), ("--count", "2"),
                    ("--pose", "near_zero"), ("--gravity",)]:
        assert survey.run("--bidirectional", *options) == 2
    assert survey.run("--auto", "--joint", "4") == 2
    assert not rig.factory.mock_calls and not survey.folder.exists()


def test_bidirectional_pairs_and_return(rig, survey, auto_rig, capsys):
    # Simulate different settled values depending on which side J4 approached from.
    wrist = rig.drives[3]
    follow = wrist.send_mit
    side = 0

    def simulate(*args):
        nonlocal side
        follow(*args)
        if abs(args[0]) > np.deg2rad(4.):
            side = np.sign(args[0])
        if args[2] and abs(rig.drives[2].position) > np.deg2rad(24.):
            wrist.position += side * np.deg2rad(.2)
            wrist.torque += side * .1

    wrist.send_mit = simulate
    assert survey.run("--bidirectional") == 0
    folder = survey.folder / "bidirectional"
    assert not auto_rig.exists() and not survey.summary.exists()
    with (folder / "summary.csv").open() as f:
        stats = list(csv.DictReader(f))
    assert len(stats) == 36
    assert [r["pose"] for r in stats[::6]] == [
        "inc_01", "dec_01", "dec_02", "inc_02", "inc_03", "dec_03"]
    assert all(float(r["stable_s"]) >= 1. - 1e-6 and r["center"] == "middle" for r in stats)
    assert float(stats[2]["target_deg"]) == pytest.approx(25. if rig.hardware == "rs" else -25.)
    with (folder / "pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    assert len(pairs) == 18
    assert {r["gravity_model"] for r in pairs} == {survey.folder.name}
    assert [r["repeat"] for r in pairs[3::6]] == ["1", "2", "3"]
    for r in pairs[3::6]:
        assert r["joint"] == r["approach_joint"] == "joint4"
        assert float(r["diff_shift_deg"]) == pytest.approx(-.4)
        assert float(r["diff_feedback_minus_ff_nm"]) == pytest.approx(-.2)
        # Opposite offsets of equal norm give a nonzero separation.
        assert float(r["inc_shift_mm"]) == pytest.approx(float(r["dec_shift_mm"]))
        assert float(r["gap_mm"]) > 1.
    with (folder / stats[0]["source"]).open() as f:
        rows = list(csv.DictReader(f))
    assert {r["pose"] for r in rows if r["phase"] == "hold"} == {r["pose"] for r in stats}
    assert all(r["direction"] in ("inc", "dec") for r in rows if r["phase"] == "hold")
    assert all(not r["direction"] for r in rows if r["phase"] == "waypoint")
    assert all(r["phase"] == "postcheck" and r["state"] == "0" for r in rows[-6:])
    assert all(abs(d.position) < 1e-6 and not d.status for d in rig.drives)
    rig.factory.reset_mock()
    capsys.readouterr()
    assert survey.run("--bidirectional", "--summary") == 0 and not rig.factory.mock_calls
    assert "角度差 -0.400°" in capsys.readouterr().out


def test_bidirectional_reach_j2(rig, survey, auto_rig):
    assert survey.run("--bidirectional", "--pose", "reach", "--joint", "2", "--repeats", "1") == 0
    folder = survey.folder / "bidirectional"
    with (folder / "pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    assert len(pairs) == 6
    assert pairs[1]["approach_joint"] == "joint2" and pairs[1]["center"] == "reach"
    center = 30. if rig.hardware == "rs" else -30.
    assert float(pairs[1]["target_deg"]) == pytest.approx(center)
    with (folder / pairs[0]["source"]).open() as f:
        rows = list(csv.DictReader(f))
    via = {r["pose"]: np.degrees(float(r["target_rad"])) for r in rows
           if r["phase"] == "waypoint" and r["joint"] == "joint2" and r["pose"].startswith("via_")}
    assert via == pytest.approx({"via_inc_01": center - 5., "via_dec_01": center + 5.})
    assert {r["pose"] for r in rows if r["phase"] == "return"} == {"middle", "near_zero"}


def test_bidirectional_cancel_skips_earlier_side_visits(rig, survey, auto_rig, monkeypatch):
    from tools.identification import gravity_route
    wrist = rig.drives[3]
    monkeypatch.setattr(gravity_route, "terminal_stop", lambda: wrist.position > np.deg2rad(3.))
    assert survey.run("--bidirectional") == 1
    folder = survey.folder / "bidirectional"
    assert not (folder / "pairs.csv").exists() and not (folder / "summary.csv").exists()
    with next(folder.glob("*_middle_j4.csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert {r["pose"] for r in rows if r["phase"] == "return"} == {"middle", "near_zero"}
    assert {r["pose"] for r in rows if r["phase"] == "hold"} == {"inc_01"}
    assert all(abs(d.position) < 1e-6 and not d.status for d in rig.drives)


@pytest.mark.parametrize("rig", ["rs"], indirect=True)
@pytest.mark.parametrize("case", ["once", "persistent", "twice", "stale", "modest", "overheat", "late"])
def test_auto_rs_rechecks_only_one_impossible_register_sample(case, rig, survey, auto_rig, capsys):
    wrist = rig.drives[3]
    read = wrist.robstride_get_param_f32_host_id
    count = 0

    def inject(register, host_id, timeout):
        nonlocal count
        value = read(register, host_id, timeout)
        if register != diag.RS_MECH_POS or not wrist.status:
            return value
        count += 1
        if count == 21:
            if case == "stale":
                wrist.stale = True
            if case == "late":
                diag.time.sleep(.101)
        if count == 20 or (case == "persistent" and count >= 20) or (case == "twice" and count == 30):
            if case == "overheat":
                wrist.temperature = 125.
            return .1 if case == "modest" else 2.23081e12
        return value

    wrist.robstride_get_param_f32_host_id = inject
    code = survey.run("--bidirectional", "--repeats", "1")
    folder = survey.folder / "bidirectional"
    with next(folder.glob("*_middle_j4.csv")).open() as f:
        rows = list(csv.DictReader(f))
    rejected = [r for r in rows if r["rejected_mech_pos_rad"]]
    assert all(abs(float(r["position_rad"])) < 1. for r in rows)
    assert all(not d.status and d.disable.called for d in rig.drives)
    if case in ("once", "twice"):
        assert len(rejected) == 1 and rejected[0]["joint"] == "joint4"
        assert float(rejected[0]["rejected_mech_pos_rad"]) == 2.23081e12
        assert rejected[0]["position_rad"] == rejected[0]["status_rad"]
    else:
        assert not rejected
    if case == "once":
        assert code == 0 and (folder / "pairs.csv").exists()
        assert "已与新状态帧核对" in capsys.readouterr().out
    else:
        assert code == 1 and not (folder / "pairs.csv").exists()
        assert count == {"modest": 20, "overheat": 20, "twice": 30}.get(case, 21)


@pytest.mark.parametrize("rig", ["rs"], indirect=True)
def test_rs_folded_plan_preview(rig, tmp_path, monkeypatch, capsys):
    from tools.identification import rs_hopcan_static as static

    monkeypatch.chdir(tmp_path)
    script = str(static.__file__)
    monkeypatch.setattr(sys, "argv", [script, "--folded", "--dry-run"])
    runpy.run_path(script, run_name="__main__")
    preview = capsys.readouterr().out
    assert "link2" in preview and "link5" in preview
    assert [line.split()[1] for line in preview.splitlines() if line.startswith("采集 ")] == [
        f"{i}_{direction}" for i in range(120, 130) for direction in ("dec", "inc")]
    assert "返回 near_zero" in preview
    assert not rig.factory.mock_calls and not Path("logs").exists()


def test_rs_folded_plan_selection(tmp_path):
    from tools.identification import rs_hopcan_static as static

    args = static.parse_args(["--orders", "124", "128", "122", "129"])
    poses = static.read_plan(args.plan, args.orders)
    assert list(poses) == [124, 128, 122, 129]
    for first, control in ((124, 128), (122, 129)):
        delta = np.degrees(poses[first] - poses[control])
        assert 8 <= delta[3] <= 8.5
        assert np.count_nonzero(delta) == 1 and poses[control][3] == 0
    assert static.parse_args(["--orders", "70"]).plan == static.ROOT / "rs_hw_static_plan.csv"
    with pytest.raises(SystemExit):
        static.parse_args(["--orders", "119", "120"])
    custom = tmp_path / "custom.csv"
    with pytest.raises(SystemExit):
        static.parse_args(["--plan", str(custom), "--folded"])
    custom.write_text("order,q_joint1,q_joint2,q_joint3,q_joint4,q_joint5,q_joint6\n"
                      "120,0,0.2,0.5,nan,0,0\n")
    args = static.parse_args(["--orders", "120", "--plan", str(custom)])
    with pytest.raises(ValueError, match="非有限"):
        static.read_plan(args.plan, args.orders)


@pytest.mark.parametrize("rig", ["rs"], indirect=True)
@pytest.mark.parametrize("return_timeout", [False, True])
def test_hopcan_six_axis_plan(rig, auto_rig, tmp_path, monkeypatch, return_timeout):
    plan = tmp_path / "plan.csv"
    plan.write_text("order,q_joint1,q_joint2,q_joint3,q_joint4,q_joint5,q_joint6\n"
                    "69,0.04,0.6,0.5,-0.4,0.5,-0.6\n70,-0.1,0.5,0.5,-0.1,0.15,-0.4\n")
    script = Path(diag.__file__).parents[1] / "identification" / "rs_hopcan_static.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--orders", "69", "70", "--plan", str(plan)])
    if return_timeout:
        acquire = diag.acquire

        def fail_on_return(*args, **kwargs):
            acquire(*args, **kwargs)
            raise RuntimeError("返回 near_zero 到位超时")

        monkeypatch.setattr(diag, "acquire", fail_on_return)
        with pytest.raises(SystemExit, match="到位超时"):
            runpy.run_path(str(script), run_name="__main__")
        assert not list(Path("logs").rglob("rs_joint_angles.csv"))
        path = next(Path("logs").rglob("rs_joint_angles_partial.csv"))
    else:
        runpy.run_path(str(script), run_name="__main__")
        path = next(Path("logs").rglob("rs_joint_angles.csv"))
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    for r, sign in zip(rows, (-1, 1, -1, 1)):
        assert len(r) == 19
        assert all(int(r[f"dir_joint{i}"]) == sign for i in range(1, 7))
    assert all(not d.status and abs(d.position) < 1.e-6 for d in rig.drives)
    with (path.parent / "raw.csv").open() as f:
        raw = list(csv.DictReader(f))
    assert {r["gravity_file"] for r in raw} == {"rs_static_112.npz"}
    assert all(r["phase"] == "postcheck" and r["state"] == "0" for r in raw[-6:])
    assert float(rows[0]["t_joint4"]) == pytest.approx(np.mean(
        [float(r["feedback_nm"]) for r in raw if r["pose"] == "69_dec"
         and r["phase"] == "hold" and r["joint"] == "joint4"][:50]))
