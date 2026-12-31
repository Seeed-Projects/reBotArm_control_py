"""Exercise both B601-DM example entry points against simulated DM serial feedback."""
import csv
import runpy
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from example import rs_hand_guidance as guidance
from reBotArm_control_py.dynamics import identified_dm


EXAMPLES = Path(guidance.__file__).parent


class DmMotor:
    def __init__(self, ident, position):
        self.ident = ident
        self.pos = position
        self.status = 0
        self.rotor = 35.
        self.sequence = 0
        self.commands = []
        self.snapshot = None
        self.ensure_mode = Mock()
        self.disable = Mock(side_effect=self._disable)

    def _disable(self):
        self.status = 0

    def enable(self):
        self.status = 1

    def request_feedback(self):
        self.sequence += 1
        state = SimpleNamespace(can_id=self.ident, arbitration_id=0x10 + self.ident, status_code=self.status,
                                pos=self.pos, vel=0., torq=0., t_mos=32., t_rotor=self.rotor)
        self.snapshot = SimpleNamespace(state=state, feedback_age_s=0., feedback_sequence=self.sequence)

    def get_state_snapshot(self):
        return self.snapshot

    def send_mit(self, pos, vel, kp, kd, torque):
        assert self.status == 1
        self.commands.append((pos, vel, kp, kd, torque))
        if kp > 0:
            self.pos = pos


@pytest.fixture
def rig(monkeypatch, tmp_path):
    # Tests must not pick up calibration files from the developer's robot.
    monkeypatch.setattr(identified_dm, "DM_PARAMS", tmp_path / "fit.npz")
    cfg = guidance.load_cfg("rebotarm_dm.yaml")
    motors = [DmMotor(i, q) for i, q in enumerate((.1, -.45, -.65, .1, -.1, .05), 1)]
    bus = Mock(spec=["add_damiao_motor", "close", "poll_feedback_once"])
    bus.add_damiao_motor.side_effect = lambda ident, host, model: motors[ident - 1]
    factory = Mock()
    factory.from_dm_serial.return_value = bus
    factory.return_value = bus
    monkeypatch.setattr(guidance, "Controller", factory)
    clock = SimpleNamespace(now=0.)

    def sleep(dt):
        clock.now += dt

    monkeypatch.setattr(guidance, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setitem(sys.modules, "rs_hand_guidance", guidance)
    output = tmp_path / "run.csv"

    def run(example, *flags, defaults=False):
        script = next(EXAMPLES.glob(f"{example}_dm_*.py"))
        options = [] if defaults else ["--no-ui"]
        if example == 12 and not defaults and "--isolated-bench" not in flags:
            options.append("--hand-guided")
        with patch.object(sys, "argv", [str(script), *options, "--output", str(output), *flags]), pytest.raises(SystemExit) as exc:
            runpy.run_path(str(script), run_name="__main__")
        return exc.value.code

    return SimpleNamespace(cfg=cfg, motors=motors, bus=bus, factory=factory, run=run, output=output)


@pytest.mark.parametrize("example", [11, 12])
def test_preflight_only_reads(rig, example):
    assert rig.run(example, "--preflight") == 0
    for m in rig.motors:
        m.ensure_mode.assert_not_called()
        m.disable.assert_not_called()
        assert m.sequence > 1 and not m.commands and m.status == 0
    assert rig.run(example, "--dry-run") == 0
    rig.factory.from_dm_serial.assert_called_once_with("/dev/ttyACM0", 921600)
    rig.factory.assert_not_called()


def test_invalid_calibration_stops_before_connect(rig):
    assert rig.run(12, "--params", "missing.npz") == 2
    rig.factory.from_dm_serial.assert_not_called()
    rig.factory.assert_not_called()


@pytest.mark.parametrize("example,flags", [(11, []), (12, []), (12, ["--hand-guided"])])
def test_dm_fresh_checkout_uses_bundle(rig, example, flags, capsys):
    for option in ([], ["--params"]):
        assert rig.run(example, "--dry-run", *flags, *option, defaults=True) == 0
        assert str(identified_dm.BUNDLED_DM_PARAMS) in capsys.readouterr().out
    assert rig.run(example, "--preflight", *flags, defaults=True) == 0
    assert all(m.sequence and not m.commands and not m.status for m in rig.motors)


@pytest.mark.parametrize("example", [11, 12])
def test_dm_local_fit_precedes_bundle_and_explicit_path_wins(rig, dm_fit, example, capsys):
    local, _ = dm_fit
    assert rig.run(example, "--dry-run", defaults=True) == 0
    assert str(local) in capsys.readouterr().out
    local.write_bytes(b"invalid calibration")
    assert rig.run(example, "--preflight", defaults=True) == 2
    rig.factory.from_dm_serial.assert_not_called()
    assert rig.run(example, "--dry-run", "--params", str(identified_dm.BUNDLED_DM_PARAMS), defaults=True) == 0
    assert str(identified_dm.BUNDLED_DM_PARAMS) in capsys.readouterr().out


@pytest.mark.parametrize("missing", ["npz", "urdf", "broken_link"])
def test_dm_incomplete_local_pair_stops_before_connect(rig, dm_fit, missing):
    params, _ = dm_fit
    if missing != "urdf":
        params.unlink()
    if missing != "npz":
        params.with_name(identified_dm.DM_REFERENCE).unlink()
    if missing == "broken_link":
        params.symlink_to("missing.npz")
    assert rig.run(11, "--preflight", defaults=True) == 2
    rig.factory.from_dm_serial.assert_not_called()


def test_dm_original_urdf_is_only_for_hand_guidance(rig, capsys):
    for example in (11, 12):
        assert rig.run(example, "--dm-urdf", "--dry-run") == 0
        assert "DM 原始 URDF" in capsys.readouterr().out
    assert rig.run(12, "--dm-urdf", "--preflight", defaults=True) == 2
    rig.factory.from_dm_serial.assert_not_called()


@pytest.mark.parametrize("example", [11, 12])
def test_dm_drag_and_home(rig, example, monkeypatch):
    # Recorded gravity regression for the rig's initial six joint positions.
    gravity = [-.07675475, -.66161911, -7.06270294, -1.85957683, .01065140, -.01090979]
    samples = []

    def operator():
        samples.append([m.commands[-1][-1] for m in rig.motors])
        if len(samples) == 1:
            # The DM J2/J3 range extends away from zero in the negative direction.
            rig.motors[1].pos -= .003
        if example == 12 and len(samples) == 2:
            return "release"
        if len(samples) == 4:
            return "q"

    monkeypatch.setattr(guidance, "read_drag_command", operator)
    assert rig.run(example, "--channel", "can1", "--start-on") == 0
    rig.factory.assert_called_once_with("can1")
    np.testing.assert_allclose(samples[0], gravity, atol=1e-8)
    assert not np.allclose(samples[2], gravity)
    for motor in rig.motors:
        motor.ensure_mode.assert_called_once_with(guidance.Mode.MIT, 1000)
        assert motor.pos == pytest.approx(0.)
        motor.disable.assert_called_once()
    if example == 12:
        with rig.output.open() as file:
            rows = list(csv.DictReader(file))
        assert rows[0]["gravity_model"] == "dm_bundled"
        assert rows and float(rows[1]["position_error_mm"]) > 0.
        marked, = [row for row in rows if row["release_mark"] == "1"]
        assert [float(marked[f"stiffness_{axis}"]) for axis in "xyz"] == [45., 45., 55.]
        assert all(float(row["joint_stiffness"]) == 2.5 for row in rows)
        assert all(float(row["joint_damping"]) == .08 for row in rows)
        assert all(float(row["torque_limit_nm"]) == .8 for row in rows)
        assert all(abs(float(row["peak_task_nm"])) <= .8 + 1e-9 for row in rows)
        assert all(float(row["damping_x"]) > 0 for row in rows)


@pytest.mark.parametrize("ui", ["--ui", "--no-ui"])
def test_dm_impedance_torque_ceiling(rig, ui):
    assert rig.run(12, "--dry-run", "--torque-limit", "1.5", ui) == 0
    assert rig.run(12, "--dry-run", "--torque-limit", "1.51", ui) == 2


@pytest.mark.parametrize("failure", ["missing", "cached", "fault", "hot", "wrong_id"])
def test_dm_aborts_before_motion(rig, failure):
    motor = rig.motors[2]
    if failure == "fault":
        motor.status = 0x0B
    elif failure == "wrong_id":
        motor.ident = 4
    elif failure == "hot":
        motor.rotor = 140.
    else:
        if failure == "cached":
            motor.request_feedback()
        motor.request_feedback = lambda: None
    assert rig.run(11) == 1
    assert all(not m.commands and m.status != 1 for m in rig.motors)


@pytest.mark.parametrize("reply,expected", [
    ("delayed", None), ("disabled", "启动时未确认 DM 使能"),
    ("fault", "DM 故障 0x9"), ("lost_after_enable", "已退出 DM 使能状态"),
])
def test_dm_joint6_enable_confirmation(rig, monkeypatch, capsys, reply, expected):
    motor = rig.motors[-1]
    request = motor.request_feedback
    enabled_reads = 0

    def feedback():
        nonlocal enabled_reads
        request()
        if motor.status == 1:
            enabled_reads += 1
            if reply == "fault":
                motor.snapshot.state.status_code = 9
            elif (reply == "disabled" or (reply == "delayed" and enabled_reads <= 2)
                  or (reply == "lost_after_enable" and enabled_reads == 2)):
                motor.snapshot.state.status_code = 0

    monkeypatch.setattr(motor, "request_feedback", feedback)
    enable = Mock(wraps=motor.enable)
    monkeypatch.setattr(motor, "enable", enable)
    monkeypatch.setattr(guidance, "read_drag_command", lambda: "q")
    assert rig.run(11) == int(expected is not None)
    enable.assert_called_once()
    if expected:
        assert f"joint6 {expected}" in capsys.readouterr().err
        assert all(cmd[2:] == (0., 0., 0.) for m in rig.motors for cmd in m.commands)
    assert all(m.status == 0 for m in rig.motors)


def test_dm_start_tolerance_is_at_upper_stop(rig):
    model = guidance.load_robot_model(rig.cfg["urdf_path"])
    q = np.zeros(6)
    q[1:3] = np.deg2rad([.1, .2])
    np.testing.assert_array_equal(guidance.checked_hold_position(model, q), np.zeros(6))
    q[2] = np.deg2rad(.201)
    with pytest.raises(RuntimeError, match="joint3"):
        guidance.checked_hold_position(model, q)


@pytest.mark.parametrize("misses", [1, 2, 3, 4, 5, 6, 9])
def test_dm_missing_rounds_recover_without_cached_positions(rig, misses):
    motor = rig.motors[0]
    motor.request_feedback()
    request = motor.request_feedback
    joints = rig.cfg["joints"][:6]

    def respond():
        if motor.request_feedback.call_count % (misses + 1) == 0:
            request()

    motor.request_feedback = Mock(side_effect=respond)
    for i in range(2):
        motor.pos += .01
        q, stamp = guidance.read_positions(rig.motors, joints)
        assert q[0] == motor.pos
        assert 0 <= guidance.time.monotonic() - stamp < guidance.SAMPLE_PERIOD
        assert motor.request_feedback.call_count == (misses + 1) * (i + 1)
    assert not any(m.commands for m in rig.motors)


def test_dm_deadline_reports_all_affected_drives(rig):
    for i in (0, 5):
        motor = rig.motors[i]
        motor.request_feedback()
        motor.request_feedback = Mock()
    with pytest.raises(RuntimeError, match="整批反馈超时.*joint1.*joint6") as err:
        guidance.read_positions(rig.motors, rig.cfg["joints"][:6])
    assert "joint2" not in str(err.value)
    assert guidance.time.monotonic() == pytest.approx(.1)
    for i in (0, 5):
        assert rig.motors[i].request_feedback.call_count > 5


def test_dm_missing_j1_does_not_hide_fault_on_j6(rig):
    rig.motors[0].request_feedback = Mock()
    rig.motors[5].status = 9
    with pytest.raises(RuntimeError, match="joint6 DM 故障"):
        guidance.read_positions(rig.motors, rig.cfg["joints"][:6])
    assert rig.motors[0].request_feedback.call_count == 1


def test_dm_deadline_overrun_does_not_invent_misses(rig):
    motor = rig.motors[0]
    motor.request_feedback = Mock(side_effect=lambda: guidance.time.sleep(.11))
    with pytest.raises(RuntimeError, match="整批反馈超时.*查询次数"):
        guidance.read_positions(rig.motors, rig.cfg["joints"][:6])
    assert motor.request_feedback.call_count == 1


def test_dm_drag_retries_share_previous_deadline(rig):
    joints = rig.cfg["joints"][:6]
    model = guidance.load_robot_model(rig.cfg["urdf_path"])
    q, stamp = guidance.read_positions(rig.motors, joints)
    guard = guidance.DragPositionCheck(model, q, stamp)
    guidance.time.sleep(.025)
    rig.motors[1].request_feedback = Mock()
    with pytest.raises(RuntimeError, match="整批反馈超时.*joint2"):
        guidance.read_positions(rig.motors, joints, drag_check=guard)
    assert guidance.time.monotonic() == pytest.approx(.1)
    assert guard.previous_stamp == stamp


def test_dm_rotor_overtemperature_interrupts_drag(rig, monkeypatch):
    stopped = Event()
    motor = rig.motors[-1]

    def disable():
        motor.status = 0
        stopped.set()

    motor.disable.side_effect = disable

    def operator():
        motor.rotor = 140.
        assert stopped.wait(2.)
        return "q"

    monkeypatch.setattr(guidance, "read_drag_command", operator)
    assert rig.run(12) == 1
    assert "joint6 140.0°C" in rig.output.with_suffix(".exit.txt").read_text()
    assert all(m.status == 0 for m in rig.motors)


@pytest.fixture
def dm_fit(rig, tmp_path):
    # A reproducible local fit without requiring the workstation's private calibration.
    model = guidance.load_robot_model(rig.cfg["urdf_path"])
    pin = guidance.pin
    fixed = pin.buildReducedModel(model, [7, 8], pin.neutral(model))
    reference = tmp_path / "ReBot_Arm_DM_fixed_gripper.urdf"
    # The fixed-tool reference also locks the massless rack-driven pinion.
    tree = ET.parse(EXAMPLES.parent / rig.cfg["urdf_path"])
    for joint in tree.findall("joint"):
        if joint.get("name") in ("finger_left", "finger_right", "pinion_joint"):
            joint.set("type", "fixed")
            for child in list(joint):
                if child.tag in ("mimic", "axis", "limit"):
                    joint.remove(child)
    tree.write(reference)
    params = identified_dm.DM_PARAMS
    blocks = np.stack([fixed.inertias[i].toDynamicParameters() for i in range(1, 7)])
    offset = np.arange(6) * .01
    np.savez(params, model="dm", mode="real", two_stage=True, dynamic_only_regressor=True,
             static_idx_g=np.arange(24), static_pi_g=blocks[:, :4].ravel(), static_has_offset=True,
             static_offset=offset, pi_phys=blocks.ravel())
    q = np.array([m.pos for m in rig.motors])
    expected = pin.computeGeneralizedGravity(fixed, fixed.createData(), q) + offset
    return params, expected


def test_dm_identified_impedance_and_gravity(rig, dm_fit, monkeypatch):
    params, expected = dm_fit
    commands = iter(["on", None, "q"])
    monkeypatch.setattr(guidance, "read_drag_command", lambda: next(commands))
    assert rig.run(12, "--params", str(params)) == 0
    with rig.output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["gravity_model"] == "dm_identified"
    np.testing.assert_allclose([float(rows[0][f"gravity_joint{i}_nm"]) for i in range(1, 7)], expected, atol=1e-12)
    assert float(rows[0]["damping_x"]) > 0.
    assert all(m.status == 0 for m in rig.motors)


@pytest.mark.parametrize("misses", [1, 5, 8])
def test_dm11_all_axes_recover_in_drag_without_replaying_commands(rig, monkeypatch, misses):
    iterations = 0
    counts = []
    polls = [0] * 6

    def drop_replies(i, motor):
        original = motor.request_feedback

        def request():
            if polls[i] <= misses:
                assert motor.status == 1 and not motor.disable.called
                assert len(motor.commands) == counts[i]
                polls[i] += 1
                if polls[i] <= misses:
                    return
            original()

        return request

    def operator():
        nonlocal iterations
        iterations += 1
        if iterations == 1:
            # One command still follows this operator callback before the next read.
            for i, motor in enumerate(rig.motors):
                counts.append(len(motor.commands) + 1)
                monkeypatch.setattr(motor, "request_feedback", drop_replies(i, motor))
            rig.motors[1].pos -= .02
        elif iterations == 2:
            assert polls == [misses + 1] * 6
            assert all(m.status == 1 and not m.disable.called for m in rig.motors)
        else:
            assert all(len(m.commands) == n + 1 for m, n in zip(rig.motors, counts))
            return "q"

    monkeypatch.setattr(guidance, "read_drag_command", operator)
    assert rig.run(11) == 0
    assert "补查后恢复 1 批" in rig.output.with_suffix(".feedback.txt").read_text()
    with rig.output.with_suffix(".last.csv").open() as f:
        before, after = csv.DictReader(f)
    assert float(after["joint2_q_rad"]) == pytest.approx(float(before["joint2_q_rad"]) - .02)
    assert float(after["wait_s"]) >= misses * guidance.DM_RETRY_INTERVAL - 1e-9
    assert float(after["time_s"]) - float(before["time_s"]) <= guidance.MAX_SAMPLE_SECONDS


def test_dm_loss_of_feedback_while_dragging_disables_all(rig, monkeypatch):
    def lose_feedback():
        rig.motors[0].request_feedback = lambda: None

    monkeypatch.setattr(guidance, "read_drag_command", lose_feedback)
    assert rig.run(11) == 1
    assert all(m.commands and m.status == 0 for m in rig.motors)
    report = rig.output.with_suffix(".feedback.txt").read_text()
    assert "手动拖动 · DM 整批反馈超时" in report and "未确认六轴失能" in report


@pytest.mark.parametrize("example, kd, gains", [
    (11, (0., 0.), (4., 4., 4., .2, .2, .2)),
    (12, (0., 0.), (8., 8., 8., .5, .5, .5)),
])
def test_guidance_damping_defaults(rig, monkeypatch, example, kd, gains):
    actual = []
    commands = iter([None, "on", None, "q"])

    def operator():
        actual.append(tuple(m.commands[-1][3] for m in rig.motors[2:4]))
        return next(commands)

    monkeypatch.setattr(guidance, "read_drag_command", operator)
    with patch.object(guidance, "initial_tuning", wraps=guidance.initial_tuning) as tuning:
        assert rig.run(example) == 0
    assert tuple(tuning.call_args.args[0].gains) == gains
    assert actual == [kd] * 4  # Handover, OFF, then ON.
    path = rig.output if example == 11 else rig.output.with_name("startup_run.csv")
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert all((float(row["joint3_kd"]), float(row["joint4_kd"])) == kd
               for row in rows if row["phase"] in ("handover", "off", "on"))

def test_dm_drains_pending_reply_before_retry(rig):
    motors = guidance.DMFeedbackGroup(rig.motors, rig.bus)
    pending = motors[2].request_feedback
    motors[2].request_feedback = Mock()
    rig.bus.poll_feedback_once.side_effect = pending
    q, _ = guidance.read_positions(motors, rig.cfg["joints"][:6])
    assert q[2] == motors[2].pos
    rig.bus.poll_feedback_once.assert_called_once()
    motors[2].request_feedback.assert_called_once()


def test_dm_retries_only_missing_drive_and_keeps_current_pose(rig):
    motors = guidance.DMFeedbackGroup(rig.motors, rig.bus)
    delayed = motors[4].request_feedback
    motors[4].request_feedback = Mock(side_effect=lambda: delayed() if motors[4].request_feedback.call_count == 2 else None)
    guidance.read_positions(motors, rig.cfg["joints"][:6])
    assert motors.recoveries == 1
    assert motors[4].request_feedback.call_count == 2
    assert all(m.sequence == 1 for m in motors)


def test_dm_feedback_failure_keeps_last_samples_and_checks_disable(rig, monkeypatch):
    iterations = 0
    originals = [m.request_feedback for m in rig.motors]

    def operator():
        nonlocal iterations
        iterations += 1
        if iterations == 275:
            # All six stop reporting. Allow fresh replies only after disable.
            for m, reply in zip(rig.motors, originals):
                m.request_feedback = lambda motor=m, read=reply: read() if motor.status == 0 else None

    monkeypatch.setattr(guidance, "read_drag_command", operator)
    monkeypatch.setattr(guidance, "process_read_count", lambda: (100, 0))
    assert rig.run(11) == 1
    report = rig.output.with_suffix(".feedback.txt").read_text()
    assert "进程额外读取 0 字节" in report
    assert "已从新反馈确认六轴失能" in report
    assert "序号增量 [0, 0, 0, 0, 0, 0]" in report
    with rig.output.with_suffix(".last.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 250 and rows[-1]["phase"] == "off"
    assert float(rows[-1]["time_s"]) > guidance.STARTUP_TRACE_AFTER_S
    assert all(float(rows[-1][f"joint{i}_q_rad"]) == motor.pos
               for i, motor in enumerate(rig.motors, 1))
    assert all(m.status == 0 for m in rig.motors)


def test_dm_unconfirmed_disable_is_not_success(rig, monkeypatch):
    monkeypatch.setattr(guidance, "read_drag_command", lambda: "q")
    rig.motors[-1].disable = Mock()  # A successful send with no change at the drive.
    assert rig.run(11) == 1
    assert "未确认六轴失能" in rig.output.with_suffix(".feedback.txt").read_text()


@pytest.mark.parametrize("example,start_on,cancel_step", [
    (11, True, None), (11, False, None), (11, True, 2), (11, True, 4), (12, True, None),
])
def test_dm_damping_restores_prior_choice_immediately(rig, monkeypatch, example, start_on, cancel_step):
    j2 = rig.motors[1]
    j2.pos = -.005
    step = 0

    def operator():
        nonlocal step
        step += 1
        # Commands follow a sample, so these positions appear in the next row.
        if step in (1, 9):
            j2.pos = .007
        elif step in (3, 10):
            j2.pos = -.005
        elif step == 16:
            j2.pos = -.009
        elif step == 31:
            return "q"
        if step == cancel_step:
            return "off"

    monkeypatch.setattr(guidance, "read_drag_command", operator)
    flags = ["--start-on"] if start_on else []
    assert rig.run(example, *flags) == 0
    with rig.output.with_suffix(".last.csv").open() as f:
        rows = list(csv.DictReader(f))
    phases = [row["phase"] for row in rows]
    assert phases[0] == ("on" if start_on else "off")
    assert phases[1:3] == ["boundary", "boundary"]
    assert phases[9] == "boundary"
    if example == 11 and start_on and cancel_step is None:
        assert phases[3:9] == ["on"] * 6
        assert phases[10:] == ["on"] * 20
        assert abs(float(rows[3]["joint2_qd_rad_s"])) > .03
    else:
        assert "on" not in phases[1:]
        assert phases[10:] == ["off"] * 20
    for m in rig.motors:
        m.disable.assert_called_once()


@pytest.mark.parametrize("stop", ["ctrl_c", "q", "panel_close"])
def test_dm11_broken_terminal_output_does_not_skip_home(rig, monkeypatch, stop):
    real_print = print
    broken = False
    events = []

    def output(*args, **kwargs):
        if broken and kwargs.get("file", sys.stdout) in (sys.stdout, sys.stderr):
            events.append(str(args[0]))
            raise BrokenPipeError("terminal log pipe closed")
        real_print(*args, **kwargs)

    def operator():
        nonlocal broken
        broken = True
        if stop == "ctrl_c":
            raise KeyboardInterrupt
        if stop == "panel_close":
            raise guidance.HomeRequested("调参窗口已关闭")
        return "q"

    monkeypatch.setattr(guidance, "read_drag_command", operator)
    monkeypatch.setattr("builtins.print", output)
    assert rig.run(11) == 0
    assert any("零位卸力完成" in line for line in events)
    assert all(m.pos == pytest.approx(0.) and m.status == 0 for m in rig.motors)
    assert "已从新反馈确认六轴失能" in rig.output.with_suffix(".feedback.txt").read_text()


def test_second_interrupt_still_aborts_return(rig, monkeypatch):
    def stop():
        raise KeyboardInterrupt

    monkeypatch.setattr(guidance, "read_drag_command", stop)
    monkeypatch.setattr(guidance, "settle_before_home", lambda *a, **kw: stop())
    assert rig.run(11) == 130
    report = rig.output.with_suffix(".feedback.txt").read_text()
    assert "Ctrl+C" in report and "KeyboardInterrupt" in report
    assert all(m.status == 0 for m in rig.motors)


def test_dm12_comparison_session_preserves_ui_settings(rig, monkeypatch):
    from contextlib import nullcontext

    panel = Mock()
    panel.read.return_value = None
    open_panel = Mock(return_value=nullcontext(panel))
    monkeypatch.setattr(guidance, "open_panel", open_panel)
    commands = iter([None, "on", None, "q"])
    monkeypatch.setattr(guidance, "read_drag_command", lambda: next(commands))
    assert rig.run(12, "--ui", "--joint-damping", "0.10", "--initial-torque-limit", "1.5") == 0
    initial = open_panel.call_args.args[0]
    assert (initial.joint_k, initial.joint_d, initial.torque_limit) == (2.5, .1, 1.5)
    with rig.output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["impedance_on"] == "0" and float(rows[0]["peak_task_nm"]) == 0.
    assert rows[-1]["impedance_on"] == "1"
    assert [float(rows[-1][k]) for k in ("joint_stiffness", "joint_damping", "torque_limit_nm")] == [2.5, .1, 1.5]


@pytest.mark.parametrize("flags", [
    ["--initial-torque-limit", "1.51"], ["--initial-torque-limit", "1.5", "--torque-limit", "1.2"],
    ["--joint-damping", "-.1"], ["--joint-damping", "nan"], ["--joint-damping", ".17"],
])
def test_dm12_comparison_flags_respect_panel_limits(rig, flags):
    assert rig.run(12, "--ui", *flags) == 2
    rig.factory.from_dm_serial.assert_not_called()


@pytest.mark.parametrize("example,flags", [
    (12, ["--joint-stiffness", "nan"]), (12, ["--joint-stiffness", "4.01"]),
    (12, ["--joint-stiffness", "-1"]),
    (11, []), (12, ["--start-on"]), (12, ["--no-ui"]),
    (12, ["--initial-torque-limit", "5.01"]), (12, ["--torque-limit", "5.01"]),
])
def test_isolated_bench_rejects_invalid_modes_before_connect(rig, example, flags):
    assert rig.run(example, "--ui", "--isolated-bench", *flags) == 2
    rig.factory.from_dm_serial.assert_not_called()


def test_dm12_bench_requires_valid_start_pose(rig, dm_fit):
    rig.motors[1].pos = np.deg2rad(.470)
    assert rig.run(12, "--ui", "--isolated-bench", "--initial-torque-limit", "5", "--preflight") == 1
    for motor in rig.motors:
        motor.ensure_mode.assert_not_called()
        assert motor.sequence and not motor.commands and motor.status == 0


@pytest.mark.parametrize("stiffness,flags", [(3., []), (2.5, ["--joint-stiffness", "2.5"])])
def test_dm12_bench_only_raises_active_impedance_limit(rig, dm_fit, monkeypatch, stiffness, flags):
    from contextlib import nullcontext

    panel = Mock()
    panel.read.return_value = None
    open_panel = Mock(return_value=nullcontext(panel))
    monkeypatch.setattr(guidance, "open_panel", open_panel)
    settle = Mock(wraps=guidance.settle_before_home)
    brake = Mock(wraps=guidance.brake_near_joint2_lower_limit)
    monkeypatch.setattr(guidance, "settle_before_home", settle)
    monkeypatch.setattr(guidance, "brake_near_joint2_lower_limit", brake)
    step = 0

    def operator():
        nonlocal step
        step += 1
        if step == 2:
            return "on"
        if 3 <= step < 23:
            rig.motors[0].pos += .04
        if step == 24:
            rig.motors[1].pos = .01
        if step == 25:
            rig.motors[1].pos = -.1
        if step == 28:
            return "q"

    monkeypatch.setattr(guidance, "read_drag_command", operator)
    assert rig.run(12, "--ui", "--isolated-bench", "--joint-damping", ".10",
                   "--initial-torque-limit", "5.0", *flags) == 0
    initial, ceiling = open_panel.call_args.args[:2]
    assert (initial.joint_k, initial.joint_d, initial.torque_limit, ceiling[-1]) == (stiffness, .1, 5., 5.)
    assert "隔离台架" in open_panel.call_args.kwargs["hardware"]
    with rig.output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["impedance_on"] == "0" and float(rows[0]["peak_task_nm"]) == 0.
    assert float(rows[1]["joint_stiffness"]) == stiffness
    assert max(float(row["peak_task_nm"]) for row in rows if row["impedance_on"] == "1") == pytest.approx(5.)
    assert float(rows[24]["torque_limit_nm"]) == float(rows[24]["peak_task_nm"]) == 1.5
    assert rows[24]["at_limit"] == "1"
    assert rows[25]["impedance_on"] == "0" and float(rows[25]["peak_task_nm"]) == 0.
    assert brake.called and all(call.args[-1] == 1.5 for call in brake.call_args_list)
    assert settle.call_args.args[3] == 1.5
    assert all(m.pos == pytest.approx(0.) and m.status == 0 for m in rig.motors)


def test_dm12_default_bench_session(rig, dm_fit, monkeypatch):
    from contextlib import nullcontext

    panel = Mock()
    panel.read.return_value = None
    open_panel = Mock(return_value=nullcontext(panel))
    monkeypatch.setattr(guidance, "open_panel", open_panel)
    commands = iter([None, "on", None, "q"])
    monkeypatch.setattr(guidance, "read_drag_command", lambda: next(commands))

    def confirm(prompt):
        assert "BENCH" in prompt
        rig.factory.from_dm_serial.assert_not_called()
        return "BENCH"

    monkeypatch.setattr("builtins.input", confirm)
    assert rig.run(12, defaults=True) == 0
    initial, ceiling, mode, joints = open_panel.call_args.args
    assert (initial.joint_k, initial.joint_d, initial.torque_limit, ceiling[-1]) == (3., .1, 5., 5.)
    assert (mode, initial.ratio, joints) == ("mass", .6, True)
    np.testing.assert_array_equal(initial.stiffness, [45, 45, 55, 2, 2, 2])
    with rig.output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["impedance_on"] == "0" and float(rows[0]["peak_task_nm"]) == 0.
    assert rows[1]["gravity_model"] == "dm_identified" and rows[1]["impedance_on"] == "1"
    assert [float(rows[1][k]) for k in ("joint_stiffness", "joint_damping", "torque_limit_nm")] == [3., .1, 5.]
    assert all(m.status == 0 for m in rig.motors)


def test_dm12_cancel_before_connect_and_missing_fit(rig, dm_fit, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert rig.run(12, defaults=True) == 1
    dm_fit[0].unlink()
    assert rig.run(12, defaults=True) == 2
    rig.factory.from_dm_serial.assert_not_called()
    rig.factory.assert_not_called()


@pytest.mark.parametrize("flags", [[], ["--params"]])
def test_dm12_default_check_modes_never_enable(rig, dm_fit, flags, capsys):
    assert rig.run(12, "--dry-run", *flags, defaults=True) == 0
    rig.factory.from_dm_serial.assert_not_called()
    assert rig.run(12, "--preflight", *flags, defaults=True) == 0
    log = capsys.readouterr().out
    assert log.count("每轴刚度 3 N·m/rad · 每轴阻尼 0.1 N·m·s/rad") == 2
    assert log.count("限幅 5 N·m") == 2
    assert all(not m.commands and not m.status for m in rig.motors)
