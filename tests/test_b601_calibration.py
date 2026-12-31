"""B601 13 / 14 integration. File I/O, algebra, polynomials and packet inspection only."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import csv
import io
import json

import numpy as np
import pytest
import yaml

from example import b601_calibration as cli
from example.b601_drawing import DrawingController, Recorder
from example.import_policyik_calibration import convert
from reBotArm_control_py.actuator import RebotArm
from reBotArm_control_py.calibration import procedure
from reBotArm_control_py.calibration.archive import TrialLog, publish, refit
from reBotArm_control_py.calibration.metrics import estimate
from reBotArm_control_py.calibration.ripple import LockIn, RippleFit
from reBotArm_control_py.calibration.session import COLUMNS, CalibrationController, Trace
from reBotArm_control_py.calibration.sweeps import plan_ripple, plan_tuning
from reBotArm_control_py.controllers.b601 import StopBlend
from tests.test_motion_dynamics import arm  # noqa: F401 - shared Hopcan-format fixture


BASE = Path(__file__).resolve().parents[1]/"urdf/RS/identified/ReBot_Arm_RS_121.urdf"
ACCEPTED = RippleFit(((126, .2, -.1), (252, .04, .03)), (), .5, .1, .96, (60, 60))
ZERO = np.zeros(6)


@pytest.fixture(autouse=True)
def no_hardware(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected hardware access")
    for method in ("connect", "_make_controller", "start_control_loop"):
        monkeypatch.setattr(RebotArm, method, forbidden)


def controller(path=BASE, raw=True, variant="rs", profile=None):
    machine = RebotArm(f"rebotarm_{variant}.yaml", rate=250 if variant == "rs" else 200)
    return CalibrationController(machine, path, calibrating=raw, mit_profile=profile)


@pytest.fixture
def derived(tmp_path):
    output = tmp_path/"measured.urdf"
    wrist = replace(ACCEPTED, terms=((240, .12, .01), (140, -.04, -.03)))
    ctrl = controller()
    publish(ctrl, BASE, {0: ACCEPTED, 4: wrist}, output)
    return output


def test_merge_both_hopcan_variants_and_preserve_plant(arm, tmp_path):
    variant, _, _, original = arm
    before = controller(original, variant=variant)
    result = tmp_path/"derived.urdf"
    fit = ACCEPTED if variant == "rs" else replace(ACCEPTED, terms=((40, .25, .12),))
    digest = publish(before, original, {0: fit}, result)
    after = controller(result, raw=False, variant=variant)
    assert digest == after.dynamics.urdf_sha256
    assert after.dynamics.ripple_terms[0][1:] == fit.terms
    assert not any(after.dynamics.ripple_terms[1:])
    assert before.dynamics.urdf_sha256 == sha256(original.read_bytes()).hexdigest()
    for q in (ZERO, before.base, .5*before.base):
        np.testing.assert_allclose(before.dynamics.gravity(q), after.dynamics.gravity(q), rtol=0, atol=1.e-10)


def test_failed_batch_or_changed_inputs_are_never_published(derived, tmp_path):
    original = tmp_path/"base.urdf"
    original.write_bytes(BASE.read_bytes())
    ctrl = controller(original)
    old = derived.read_bytes()
    with pytest.raises(ValueError, match="R²"):
        publish(ctrl, original, {0: ACCEPTED, 1: replace(ACCEPTED, r2=.07)}, derived)
    assert derived.read_bytes() == old and not list(tmp_path.glob("*.bak"))
    with pytest.raises(ValueError, match="保留"):
        publish(ctrl, original, {0: ACCEPTED}, original)
    original.write_bytes(original.read_bytes()+b"\n")
    with pytest.raises(ValueError, match="已变化"):
        publish(ctrl, original, {0: ACCEPTED}, derived)
    assert derived.read_bytes() == old
    publish(ctrl, BASE, {0: ACCEPTED}, derived)
    assert next(tmp_path.glob("*.bak")).read_bytes() == old


def policy_pair(tmp_path, derived):
    group = controller()._arm_group
    axes = [dict(name=j.name, model=j.model, motor_id=j.motor_id, feedback_id=j.feedback_id,
                 kp=kp, kd=kd) for j, kp, kd in zip(group._jcfgs, [220, 215, 220, 130, 120, 105],
                                                   [20, 22, 22, 5.8, 5.3, 4.5])]
    cfg = dict(arm="rs", end_effector_frame="gripper_end", rate=250, calibration_dir="paired",
               joints=axes, ripple_scale=[.85, 0., 0., 0., [.95, .70], 0.],
               ripple_lead_s=[.0035, 0., 0., 0., .005, 0.], friction_scale=.35)
    config = tmp_path/"source.yaml"
    config.write_text(yaml.safe_dump(cfg))
    directory = tmp_path/"paired"
    directory.mkdir()
    (directory/"source.urdf").write_bytes(derived.read_bytes())
    return cfg, config


def test_same_base_import_preserves_order_and_is_standalone(tmp_path, derived):
    cfg, source = policy_pair(tmp_path, derived)
    prefix = tmp_path/"local"/"calibrated"
    model, profile = convert(source, BASE, prefix)
    assert not model.exists() and not profile.exists()
    convert(source, BASE, prefix, apply=True)
    convert(source, BASE, prefix, apply=True)
    assert model.read_bytes() == derived.read_bytes()
    assert yaml.safe_load(source.read_bytes()) == cfg
    (tmp_path/"paired").rename(tmp_path/"external_offline")
    tune = controller(model, raw=False, profile=profile)
    assert tune.profile.kp[0] == 220 and tune.profile.kd[0] == 20
    assert tune.profile.ripple_scale[4] == (.95, .70)
    assert tuple(tune._drive.order[:, 4]) == (240., 140.)
    assert tune.mit_profile_sha256 == sha256(profile.read_bytes()).hexdigest()
    tune.prepare_baseline([4])
    assert tune.profile.ripple_scale[4] == 0. and tune.profile.ripple_lead_s[4] == 0.
    assert tune.profile.ripple_scale[0] == .85


def test_import_refuses_swapped_joints_mixed_models_and_unrelated_files(tmp_path, derived, arm):
    cfg, source = policy_pair(tmp_path, derived)
    previous = tmp_path/"result.mit.yaml"
    previous.write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="已有"):
        convert(source, BASE, tmp_path/"result", apply=True)
    assert previous.read_bytes() == b"unrelated"
    assert not (tmp_path/"result.urdf").exists()
    if arm[0] == "rs":
        with pytest.raises(ValueError, match="批次"):
            convert(source, arm[3])
    cfg["joints"].reverse()
    source.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="轴序"):
        convert(source, BASE)
    (tmp_path/"paired"/"extra.urdf").write_bytes(BASE.read_bytes())
    with pytest.raises(ValueError, match="唯一"):
        convert(source, BASE)


def test_checked_file_and_packet_damping_no_doubled_feedforward(tmp_path, derived, monkeypatch):
    cfg, source = policy_pair(tmp_path, derived)
    model, profile = convert(source, BASE, tmp_path/"tuned", apply=True)
    machine = RebotArm("rebotarm_rs.yaml", rate=250)
    ctrl = DrawingController(machine, identified_urdf=model, mit_profile=profile)
    ctrl._prepare_geometry()
    q = np.deg2rad([0., 45., 60., 0., 0., 0.])
    ctrl._reset(q)
    ctrl._start_blend = StopBlend(q, q, ctrl._limits)
    ctrl._running, ctrl._takeover = True, False
    group = machine.arm
    group.motion_feedback_age = np.zeros(6)
    group.motion_feedback_velocity = ZERO.copy()
    group.motion_feedback_torque = ctrl.dynamics.gravity(q)
    monkeypatch.setattr(group, "read_motion_feedback", lambda **kw: (q.copy(), ZERO.copy()))
    monkeypatch.setattr(machine.gripper, "read_motion_feedback", lambda **kw: None)
    packets = []
    monkeypatch.setattr(group, "send_mit", lambda pos, **kw: packets.append(kw))
    log = io.StringIO()
    ctrl.recorder = Recorder(ctrl, None, log)
    ctrl.recorder.step = "HOME"
    for _ in range(40):
        ctrl._loop_cb(machine, .004)
    assert not ctrl.last_error and len(packets) == 40
    last = packets[-1]
    assert last["strict"]
    np.testing.assert_allclose(last["kp"], [j["kp"] for j in cfg["joints"]])
    np.testing.assert_allclose(last["kd"], [20., 22., 22., 5., 5., 4.5])
    nominal = ctrl.dynamics.gravity(q)
    expected = np.array([.85*(.2+.04), 0., 0., 0., .95*.12-.70*.04, 0.])
    assert abs(packets[0]["tau"][0]-nominal[0]) < .01
    np.testing.assert_allclose(last["tau"], nominal+expected, atol=1.e-9)
    assert group._mit_kp[0] == 50.
    ctrl.recorder.flush()
    row = list(csv.DictReader(io.StringIO(log.getvalue())))[-1]
    assert float(row["ripple_nm_5"]) == pytest.approx(expected[4])
    assert float(row["ripple_guard_1"]) == 1.
    v = np.full(6, .1)
    drive = ctrl._drive
    _, _, motor = drive.command(.004, group, q, v, ZERO)
    np.testing.assert_allclose(drive.damping, [0, 0, 0, .08, .03, 0], atol=1.e-12)
    factor = sum((c*np.cos(k*.1*.0035)+s*np.sin(k*.1*.0035))/(1+(k*.1/(52*np.pi))**4)
                 for k, c, s in ACCEPTED.terms)
    assert drive.ripple[0] == pytest.approx(.85*factor)
    np.testing.assert_allclose(motor, drive.friction+drive.damping+drive.ripple)


def test_profile_validation_binding_and_idle_interpolation(derived, tmp_path):
    ctrl = controller(derived, raw=False)
    profile = ctrl.profile.edit(0, ripple_scale=(.7, .2), kp=100., kd=8., ripple_lead_s=.004)
    path = tmp_path/"measured.mit.yaml"
    publish(ctrl, derived, profile, path)
    assert controller(derived, raw=False, profile=path).profile == profile
    with pytest.raises(ValueError, match="SHA256"):
        controller(BASE, raw=False, profile=path)
    for bad in [profile.edit(0, kp=float("nan")), profile.edit(1, kd=23.),
                profile.edit(1, ripple_scale=.8), profile.edit(0, ripple_scale=(.5,)),
                profile.edit(3, friction_scale=True), profile.edit(2, ripple_lead_s=.006),
                replace(profile, rate_hz=200), replace(profile, arm="dm"), replace(profile, kp=(1.,))]:
        with pytest.raises(ValueError):
            ctrl.check(bad)
    drive = ctrl._drive
    drive.request(profile, .1)
    drive._advance(.05)
    assert drive.params[0, 0] == pytest.approx(75.)
    assert drive.profile != profile
    drive._advance(.05)
    assert drive.profile == profile and drive.transition is None
    drive.guard.muted[0] = True
    with pytest.raises(RuntimeError, match="错相"):
        ctrl.check_phase()


def pair_rows(direction):
    t = np.arange(.004, 8., .004)
    q = direction * .1 * (t-4.)
    v = direction * .1 * np.ones_like(q)
    rows = np.zeros((len(t), len(COLUMNS)))
    gravity = .35 + np.cos(q)
    tau = gravity + .4*direction + .26*np.cos(126*q) + .05*np.sin(252*q)
    rows[:, :7] = np.column_stack([t, q, q, v, tau, gravity, v])
    rows[:, -2] = np.arange(len(t))
    rows[:, -1] = t
    return rows


def test_ripple_fit_uses_raw_velocity_only_in_the_recorded_direction():
    forward, reverse = pair_rows(1), pair_rows(-1)
    for rows in (forward, reverse):
        # A wrong-sign motor sample is not evidence for the opposite pass.
        rows[::5, COLUMNS.index("dq_rad_s")] *= -1.
        rows[::5, COLUMNS.index("tau_nm")] += 2.
    traces = [Trace(forward), Trace(reverse)]
    fit = procedure.fit_passes(traces, "rs", 0)
    assert fit.counts == (len(forward)-len(forward[::5]),)*2
    np.testing.assert_allclose(fit.terms, [(126, .26, 0.), (252, 0., .05)], atol=1.e-8)
    reverse[:, COLUMNS.index("dq_rad_s")] = .1
    with pytest.raises(ValueError, match="双向"):
        procedure.fit_passes([Trace(forward), Trace(reverse)], "rs", 0)


def test_acquisition_journal_replays_only_complete_same_model_pairs(tmp_path):
    ctrl = controller()
    log = TrialLog(tmp_path, ctrl, SimpleNamespace(dry_run=True))
    log.status("acquiring")
    for direction, name in ((1, "forward"), (-1, "reverse")):
        if direction < 0:
            with pytest.raises(ValueError, match="正反"):
                refit(log.path, ctrl, [0])
        file = f"{name}.csv"
        rows = pair_rows(direction)
        log.note("begin", file=file, axis=1, name=name)
        log.write_rows(file, rows)
        log.note("complete", file=file, samples=len(rows))
    log.status("completed")
    fit = refit(log.path, ctrl, [0])[0]
    np.testing.assert_allclose(fit.terms, [(126, .26, 0.), (252, 0., .05)], atol=1.e-8)
    path = tmp_path/"refitted.urdf"
    argv = ["--arm", "rs", "--identified-urdf", str(BASE), "--joints", "1", "--refit", str(log.path),
            "--output", str(path)]
    assert cli.main(13, argv+["--dry-run"]) == 0 and not path.exists()
    assert cli.main(13, argv) == 0 and path.exists()
    with pytest.raises(ValueError, match="不匹配"):
        refit(log.path, controller(path), [0])
    with (log.path/"forward.csv").open("a") as fp:
        fp.write(",".join(["0"]*len(COLUMNS))+"\n")
    with pytest.raises(ValueError, match="截断"):
        refit(log.path, ctrl, [0])
    with pytest.raises(ValueError, match="时序"):
        Trace(rows[::-1])


def test_anchor_and_planned_sweeps_at_full_excursion(arm):
    variant = arm[0]
    ctrl = controller(arm[3], variant=variant)
    ctrl.preview(ZERO)
    sign = 1 if variant == "rs" else -1
    np.testing.assert_allclose(np.rad2deg(ctrl.base), [0., 45*sign, 60*sign, 0., 0., 0.])
    for j in (1, 4):
        approach, passes, leave = plan_ripple(ctrl._planner, ctrl.base, j, 6.)
        forward, reverse = [s.path for s in passes]
        nodes = [approach, forward, reverse, leave]
        np.testing.assert_allclose(nodes[0].controls[0, 0], ctrl.base)
        np.testing.assert_allclose(nodes[-1].goal, ctrl.base)
        for earlier, later in zip(nodes, nodes[1:]):
            np.testing.assert_allclose(earlier.goal, later.controls[0, 0])
        assert np.rad2deg(forward.peak_speed) <= 6.
        assert np.rad2deg(forward.goal[j]-ctrl.base[j]) == pytest.approx(20. if j == 1 else 30.)
        stage_a, stage_b = plan_tuning(ctrl._planner, ctrl.base, j, variant, ACCEPTED.terms,
                                       15., False, False, False)
        assert [s.name for s in stage_a] == ["off", "on", "slow"]
        assert stage_a[0].path is stage_a[1].path
        if j == 4:
            assert [s.speed_deg_s for s in stage_b] == [12., 28.]
        for sweep in stage_a + stage_b:
            path = sweep.path
            np.testing.assert_allclose(path.sample(0.).q, ctrl.base)
            np.testing.assert_allclose(path.sample(path.duration).q, ctrl.base)
            assert np.rad2deg(path.peak_speed) <= sweep.speed_deg_s + 1.e-6
            knots = np.array([path.sample(t).q for t in path.times]) - ctrl.base
            np.testing.assert_allclose(np.delete(knots, j, axis=1), 0., atol=1.e-9)
            assert np.rad2deg(knots[:, j].max()) == pytest.approx(sweep.amplitude_deg)
            assert np.rad2deg(knots[:, j].min()) == pytest.approx(-sweep.amplitude_deg)


@pytest.mark.parametrize("response,levels,selected", [
    ((.85, .55), [.25, .5, .75, 1.], (.85, .55)),
    ((.20, .20), [.25], .2),
    ((.8, 0.), [.25], (.25, 0.)),
    (None, [.25], 0.),
])
def test_2a_progressive_probes_stop_on_weak_response(derived, response, levels, selected, monkeypatch):
    ctrl = controller(derived, raw=False)
    estimates = estimate(ctrl.dynamics, ctrl.profile.models)
    def switch(profile):
        ctrl._drive.profile = ctrl.check(profile)
    monkeypatch.setattr(ctrl, "switch", switch)
    seen = []
    attempts = []
    def lockin(off, on, terms, probe_scale):
        seen.append(probe_scale)
        if response is None:
            return LockIn((0., 0.), 0., 0., 0., (), (), False)
        return LockIn(response, .003, .02, .002, (.9, .9), response, True, .9)
    monkeypatch.setattr(procedure, "analyze_pair", lockin)
    def take(unit, sweep, stage):
        attempts.append((sweep.name, unit.profile.ripple_scale[0]))
        v = np.deg2rad(np.repeat([1., -1.], 200)*(6 if sweep.name == "slow" else 15))
        return SimpleNamespace(sliding=v, residual=.3*np.sign(v)+.1*v, lockin=None)
    log = SimpleNamespace(note=lambda *a, **k: None, take=take)
    sweeps = [SimpleNamespace(name=name) for name in ("off", "on", "slow")]
    result = procedure.friction_stage(ctrl, ctrl.profile, {0: (sweeps, [])}, estimates, log)
    assert result.ripple_scale[0] == selected and seen == levels
    assert attempts == [("off", 0.)]+[("on", level) for level in levels]+[("slow", selected)]
    assert result.ripple_lead_s[0] == (.003 if response else 0.)


def test_cli_check_only_and_offline_apply_do_not_connect(derived, tmp_path):
    common = ["--arm", "rs", "--identified-urdf", str(derived), "--joints", "1"]
    assert cli.main(13, common) == 0
    assert cli.main(14, common+["--check-only"]) == 0
    profile = derived.with_suffix(".initial.mit.yaml")
    assert cli.main(14, common+["--offline-only"]) == 0
    assert not profile.exists()
    assert cli.main(14, common+["--offline-only", "--apply"]) == 0
    assert controller(derived, raw=False, profile=profile).profile.kp[0] > 0
    assert not derived.with_suffix(".mit.yaml").exists()
    with pytest.raises(SystemExit):
        cli.options(14, common+["--skip-friction", "--skip-gains"])
    with pytest.raises(SystemExit):
        cli.options(14, common+["--check-only", "--real"])
    with pytest.raises(SystemExit):
        cli.options(13, common+["--output", str(derived)])


def test_ripple_preserves_requested_order_and_tuning_sorts():
    args = ["--arm", "rs", "--identified-urdf", str(BASE), "--joints", "4", "2", "4", "1"]
    assert cli.options(13, args).axes == [3, 1, 0]
    assert cli.options(14, args).axes == [0, 1, 3]


@pytest.mark.parametrize("fault", ["interrupt", "write", "park", "disconnect"])
def test_fault_never_publishes_or_retries_home(tmp_path, monkeypatch, fault):
    ctrl = controller()
    output = tmp_path/"new.urdf"
    args = SimpleNamespace(log_dir=tmp_path, dry_run=False, no_backup=False,
                           identified_urdf=BASE, output=output)
    actions = []
    monkeypatch.setattr(ctrl, "begin", lambda: actions.append("begin"))
    def capture(ctrl, paths, log):
        log.pending = "test.csv"
        ctrl.rows = pair_rows(1).tolist()
        if fault == "interrupt":
            raise KeyboardInterrupt
        if fault == "write":
            raise RuntimeError("communication error")
        log.pending = None
        return {0: ACCEPTED}
    def park(timeout):
        actions.append("park")
        if fault == "park":
            raise RuntimeError("HOME failed")
    def end(*, home):
        assert home is False
        actions.append("end")
        if fault == "disconnect":
            raise RuntimeError("disconnect failed")
    monkeypatch.setattr(cli, "calibrate", capture)
    monkeypatch.setattr(ctrl, "park", park)
    monkeypatch.setattr(ctrl, "end", end)
    with pytest.raises(KeyboardInterrupt if fault == "interrupt" else RuntimeError):
        cli.acquire(ctrl, args, {}, 1., None)
    assert actions == (["begin", "end"] if fault in ("interrupt", "write") else ["begin", "park", "end"])
    assert not output.exists()
    status = next(tmp_path.glob("*/status.json"))
    assert json.loads(status.read_text())["result"] == ("interrupted" if fault == "interrupt" else "error")
    assert (status.parent/"partial-test.csv").exists() == (fault in ("interrupt", "write"))


@pytest.mark.parametrize("raw", [True, False], ids=["ripple-13", "autotune-14"])
def test_only_autotune_checks_trial_samples(monkeypatch, raw):
    ctrl = controller(raw=raw)
    ctrl._prepare_geometry()
    if raw:
        _, passes, _ = plan_ripple(ctrl._planner, ctrl.base, 0, 6.)
        sweep = passes[1]
    else:
        friction, _ = plan_tuning(ctrl._planner, ctrl.base, 0, "rs", (), 15., False, False, True)
        sweep = friction[0]
    assert sweep.speed_deg_s == 6.
    q = sweep.path.controls[0, 0].copy()
    ctrl._reset(q)
    ctrl._moving, ctrl._takeover = True, False
    ctrl.trial, ctrl._stream.path = sweep, sweep.path
    group = ctrl._arm_group
    group.motion_feedback_age[:] = .002
    group.motion_feedback_velocity = ZERO.copy()
    group.motion_feedback_torque = ZERO.copy()
    group._motion_frames["joint1"] = (1, 500.)
    monkeypatch.setattr(group, "read_motion_feedback", lambda **kw: (q.copy(), group.motion_feedback_velocity))
    monkeypatch.setattr(ctrl.rebotarm.gripper, "read_motion_feedback", lambda **kw: None)

    # Reproduce the reported J1 reverse sample at the 6 deg/s setting.
    group.motion_feedback_velocity[0] = np.deg2rad(-30.)
    if raw:
        ctrl._playback(.004)
        ctrl._mit_command = ZERO.copy()
        ctrl._after_command(.004)
        assert ctrl.rows[0][COLUMNS.index("dq_rad_s")] == pytest.approx(np.deg2rad(-30.))
        assert ctrl._previous_tau is None
    else:
        with pytest.raises(RuntimeError, match="瞬时速度超限 -30"):
            ctrl._playback(.004)

    # Neither procedure bypasses the SDK's drive feedback validation.
    for speed in (np.nan, ctrl._model.velocityLimit[0]+.1):
        group.motion_feedback_velocity[0] = speed
        with pytest.raises(RuntimeError, match="Invalid drive velocity"):
            ctrl._playback(.004)


def test_feedback_clock_uses_only_fresh_samples_and_interpolates_reference():
    ctrl = controller()
    q = ctrl.base.copy()
    ctrl._reset(q)
    ctrl._moving, ctrl._rest = True, False
    ctrl.trial = SimpleNamespace(axis=0)
    ctrl._mit_command = ZERO.copy()
    group = ctrl._arm_group
    group.motion_feedback_torque = ctrl.dynamics.gravity(q)
    group.motion_feedback_velocity = ZERO.copy()
    group.motion_feedback_age[:] = .002
    for i in range(80):
        group._motion_frames["joint1"] = (i, 500.+i*.004)
        ctrl._q_target[0] = i*.004+.002
        ctrl._last_q[0] = i*.004
        ctrl._qd_target[0] = 1.
        ctrl._after_command(.004)
        ctrl._after_command(.004)
    assert len(ctrl.rows) == 80
    trace = Trace(ctrl.rows)
    np.testing.assert_allclose(trace.ref[1:], trace.q[1:], atol=1.e-12)
    np.testing.assert_allclose(trace.sliding, 1., atol=1.e-10)


def test_output_preflight_before_any_motion_and_independent_retuning(derived, tmp_path, monkeypatch):
    profile = tmp_path/"prior.mit.yaml"
    ctrl = controller(derived, raw=False)
    publish(ctrl, derived, ctrl.profile, profile)
    args = cli.options(14, ["--arm", "rs", "--identified-urdf", str(derived), "--mit-profile", str(profile)])
    assert args.output == derived.with_suffix(".retuned.mit.yaml")
    args.log_dir = tmp_path
    args.output = tmp_path/"hardware.yaml"
    args.output.write_text("channel: can0\n")
    monkeypatch.setattr(ctrl, "begin", lambda: pytest.fail("output error should precede takeover"))
    with pytest.raises(ValueError, match="b601-mit"):
        cli.acquire(ctrl, args, {}, 1., None)
    assert args.output.read_text() == "channel: can0\n"


def test_publication_follows_completed_park_and_disconnect(tmp_path, monkeypatch):
    ctrl = controller()
    args = SimpleNamespace(log_dir=tmp_path, dry_run=False, no_backup=False, identified_urdf=BASE,
                           output=tmp_path/"new.urdf")
    order = []
    monkeypatch.setattr(ctrl, "begin", lambda: order.append("begin"))
    monkeypatch.setattr(cli, "calibrate", lambda *a: {0: ACCEPTED})
    monkeypatch.setattr(ctrl, "park", lambda duration: order.append("park"))
    def end(*, home):
        assert home is False and not args.output.exists()
        order.append("end")
    monkeypatch.setattr(ctrl, "end", end)
    cli.acquire(ctrl, args, {}, 1., None)
    assert order == ["begin", "park", "end"]
    status = json.loads(next(tmp_path.glob("*/status.json")).read_text())
    assert status["result"] == "completed"
    assert status["output_sha256"] == sha256(args.output.read_bytes()).hexdigest()
