"""RS two-stage identification regression tests. No physical CAN required."""
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pinocchio as pin
import pytest

from example import rs_dynamic_identification as dyn
from example import rs_hopcan
from example import rs_training_plan as route
from reBotArm_control_py.dynamics.hopcan_rs import FUSED_NAME, load_fused_rs_model
from reBotArm_control_py.dynamics.static_rs import load_rs_static_gravity
from reBotArm_control_py.dynamics.rs_urdf import load_rs_urdf

cal = importlib.import_module("example.13_rs_gravity_identification")
BUILTIN = cal.DEFAULT_RS_IDENTIFICATION.parent / "rs_static_121.npz"


@pytest.fixture
def model():
    return cal.load_identified_rs_model(cal.load_robot_model(cal.load_cfg("rebotarm_rs.yaml")["urdf_path"]))


@pytest.fixture
def payload(model):
    # Synthetic physical inertias with an equivalent base parameter vector.
    pi = np.concatenate([i.toDynamicParameters() for i in model.inertias[1:]]) * 1.13
    data, zero = model.createData(), np.zeros(6)
    rng = np.random.default_rng(1)
    reg = []
    for _ in range(40):
        q, v, a = rng.normal(size=(3, 6))
        full = pin.computeJointTorqueRegressor(model, data, q, v, a).copy()
        reg.append(full - pin.computeJointTorqueRegressor(model, data, q, zero, zero))
    reg = np.vstack(reg)
    cols = []
    for j in range(60):
        if np.linalg.matrix_rank(reg[:, cols + [j]], tol=1e-8) > len(cols):
            cols.append(j)
    beta = np.linalg.lstsq(reg[:, cols], reg @ pi, rcond=None)[0]
    with np.load(BUILTIN) as f:
        return dict(model="rs", mode="real", two_stage=True, dynamic_only_regressor=True,
                    static_has_offset=True, static_idx_g=f["idx_g"], static_pi_g=f["pi_hat"][:10],
                    static_offset=f["offset"], pi_phys=pi, base_cols=cols, beta_inertial=beta)


def test_fused_dynamics_keep_static_gravity_and_replace_inertia(tmp_path, payload, model):
    np.savez(tmp_path / FUSED_NAME, **payload)
    fused, gravity, _ = load_fused_rs_model(model, tmp_path)
    reference = load_rs_static_gravity(model, "static-121")
    np.testing.assert_array_equal(fused.armature, np.zeros(6))
    assert np.any(model.armature > 0)
    for q in (np.zeros(6), np.array([.2, .6, 1.1, -.4, .2, -.2])):
        np.testing.assert_array_equal(gravity(q), reference(q))
        expected = pin.crba(model, model.createData(), q) - np.diag(model.armature)
        np.testing.assert_allclose(pin.crba(fused, fused.createData(), q), 1.13 * expected, atol=1e-12)
    for script in ("11_rs_hand_guided_damping.py", "12_rs_cartesian_impedance.py"):
        cmd = [sys.executable, str(cal.ROOT / "example" / script), "--params", str(tmp_path / FUSED_NAME), "--dry-run"]
        assert "fused-" in subprocess.check_output(cmd, text=True)
        assert subprocess.run(cmd + ["--gravity-npz", str(BUILTIN)], capture_output=True).returncode == 2


def test_fused_step_frame_overrides_legacy_pivot_inference(tmp_path, payload, model):
    path = tmp_path / FUSED_NAME
    np.savez(path, **payload, static_frame="step")
    _, gravity, _ = load_fused_rs_model(model, path)
    q = np.array([.2, .6, 1.1, -.4, .2, -.2])
    reg = pin.computeJointTorqueRegressor(model, model.createData(), q, np.zeros(6), np.zeros(6))
    idx = payload["static_idx_g"]
    expected = reg[:, 10 * (idx // 4) + idx % 4] @ payload["static_pi_g"] + payload["static_offset"]
    np.testing.assert_allclose(gravity(q), expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("key,value", [
    ("mode", "sim"), ("model", "dm"), ("two_stage", False), ("dynamic_only_regressor", False),
    ("pi_phys", np.zeros(60)), ("beta_inertial", np.ones(36)), ("static_offset", np.full(6, np.nan)),
    ("static_idx_g", np.arange(10)), ("base_cols", np.arange(36) + 50),
])
def test_invalid_fused_fit_rejected(tmp_path, payload, model, key, value):
    payload[key] = value
    np.savez(tmp_path / FUSED_NAME, **payload)
    with pytest.raises(ValueError):
        load_fused_rs_model(model, tmp_path)


def test_dynamic_confirmation_and_interruption_do_not_advance(tmp_path, monkeypatch):
    args = SimpleNamespace(hopcan_dir=tmp_path, channel="fake", speed=.5)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", Mock(side_effect=["START", "DYNAMIC"]))
    monkeypatch.setattr(dyn, "verify_sources", lambda *a, **kw: None)
    monkeypatch.setattr(dyn, "write_plan", Mock(return_value=np.zeros((301, 7))))
    def interrupted(channel, batch, cmd, cwd):
        (batch / "collector.log").write_text("收到 Ctrl+C\n[采集完成]\nfinish\n")
    run = Mock(side_effect=interrupted)
    with pytest.raises(RuntimeError, match="取消"):
        dyn.collect_dynamic(args, tmp_path, run)
    run.assert_not_called()
    with pytest.raises(RuntimeError, match="未完整"):
        dyn.collect_dynamic(args, tmp_path, run)
    run.assert_called_once()
    assert not (tmp_path / "val").exists()


def test_auto_resume_gripper_failure_keeps_train_and_checks_before_validation(tmp_path, monkeypatch):
    args = SimpleNamespace(hopcan_dir=tmp_path, channel="fake", speed=1., auto_real=True)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("unexpected confirmation"))
    monkeypatch.setattr(dyn, "verify_sources", lambda *a, **kw: None)
    order = []
    plan = np.zeros((301, 7))
    plan[:, 0] = np.arange(len(plan)) * .02

    def write_plan(source, split, path):
        path.write_text(split)
        return plan

    def acquire(channel, batch, cmd, source):
        split = batch.name
        order.append(split)
        (batch / "collector.log").write_text("[采集完成]\nfinish\n")
        q = plan[:, 1:]
        np.savez(batch / f"rs_{split}_real_records.npz", model="rs", split=split,
                 time=plan[:, 0], names=cal.JOINTS, qpos=q, qvel=q, tau=q, q_des=q)
        raise cal.BatchRestCheckFailed("J7")

    def retry(n, *, gravity="same", recheck=lambda _: order.append("check")):
        folder = tmp_path / f"dynamic_{n}"
        folder.mkdir()
        (folder / "rs_gravity.npz").write_text(gravity)
        return dyn.collect_dynamic(args, folder, acquire, recheck=recheck)

    monkeypatch.setattr(dyn, "write_plan", write_plan)
    with pytest.raises(cal.BatchRestCheckFailed, match="J7"):
        retry(1)
    assert order == ["train"] and not (tmp_path / "auto_val.json").exists()
    with pytest.raises(cal.RestCheckFailed):
        retry(2, recheck=Mock(side_effect=cal.RestCheckFailed("still offset")))
    assert order == ["train"]
    with pytest.raises(ValueError, match="不一致"):
        retry(3, gravity="changed")
    args.speed = .5
    with pytest.raises(ValueError, match="不一致"):
        retry(4)
    args.speed = 1.
    with pytest.raises(cal.BatchRestCheckFailed, match="J7"):
        retry(5)
    assert order == ["train", "check", "val"]
    records = retry(6)
    assert [p.parent.parent.name for p in records] == ["dynamic_1", "dynamic_5"]
    assert order.count("train") == order.count("val") == 1
    records[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="不一致"):
        retry(7)


def test_one_command_auto_all_stops_at_export_and_never_prompts(tmp_path, monkeypatch):
    session = tmp_path / "test_session"
    session.mkdir()
    (session / "session.txt").write_text(cal.PLAN_DIGEST + " fake")
    output = tmp_path / "repeat.npz"
    monkeypatch.setattr(sys, "argv", [
        "13", "--all", "--auto-real", "--resume", str(session), "--channel", "fake",
        "--speed", "1.0", "--output", str(output)])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("unexpected confirmation"))
    monkeypatch.setattr(dyn, "preview", Mock())
    monkeypatch.setattr(dyn, "verify_sources", lambda *a, **kw: None)
    monkeypatch.setattr(cal.subprocess, "Popen", lambda *a, **kw: pytest.fail("child process"))
    calls = []

    def static(channel, work, routes, accepted):
        assert work == session and channel == "fake"
        calls.append("static")
        accepted.update({i: np.zeros((2, 19)) for i in cal.TARGETS})

    def fit(pairs, folder, dest, model):
        assert len(pairs) == 100
        dest.write_bytes(BUILTIN.read_bytes())

    def plan(source, split, path):
        path.write_text(split)
        return np.zeros((201, 7))

    def record(channel, batch, cmd, source):
        assert channel == "fake" and cmd[cmd.index("--speed") + 1] == "1.0"
        calls.append(batch.name)
        (batch / "collector.log").write_text("[采集完成]\nfinish\n")
        q = np.zeros((201, 6))
        np.savez(batch / f"rs_{batch.name}_real_records.npz", model="rs", split=batch.name,
                 time=np.arange(201)*.02, names=cal.JOINTS, qpos=q, qvel=q, tau=q, q_des=q)

    def export(args, model, gravity, records, folder, dest, env):
        assert dest == output and len(records) == 2
        calls.append("export")

    monkeypatch.setattr(cal, "collect_round", static)
    monkeypatch.setattr(cal, "fit", fit)
    monkeypatch.setattr(dyn, "write_plan", plan)
    monkeypatch.setattr(cal, "run_motion", record)
    monkeypatch.setattr(dyn, "fit_dynamic", export)
    assert cal.main() == 0
    assert calls == ["static", "train", "val", "export"]


def test_hopcan_accepts_repo_or_dynamic_subdirectory(tmp_path):
    subdir = tmp_path / dyn.DYNAMIC_DIR
    subdir.mkdir()
    assert dyn.dynamic_directory(tmp_path) == dyn.dynamic_directory(subdir) == subdir
    with pytest.raises(ValueError, match="SHA-256.*Parameter-Identification.*main"):
        dyn.verify_sources(subdir)


def test_changed_plan_rejected_before_snapshot(tmp_path):
    folder = tmp_path / "result/generate_traj"
    folder.mkdir(parents=True)
    (folder / "rs_train_traj.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="轨迹校验失败"):
        route.write_plan(tmp_path, "train", tmp_path / "snapshot.csv")
    assert not (tmp_path / "snapshot.csv").exists()


@pytest.fixture
def legacy_plan(pinned_hopcan):
    # A full main clone includes the legacy CSV. Never run the old scripts.
    result = subprocess.run(["git", "show", "47dd8ab91830417381ba6324a2035cef8061201d:"
                             "Dynamic-Parameter-Identification/result/generate_traj/rs_train_traj.csv"],
                            cwd=pinned_hopcan, capture_output=True)
    if result.returncode:
        pytest.skip("Hopcan pre-PR data unavailable in this checkout")
    return np.loadtxt(result.stdout.splitlines(), delimiter=",", skiprows=1)


@pytest.fixture
def pinned_hopcan():
    if not (dyn.HOPCAN_DIR / "src/identify_dynamics.py").is_file():
        pytest.skip("Hopcan RS checkout not installed")
    dyn.verify_sources(dyn.HOPCAN_DIR)
    return dyn.HOPCAN_DIR


def test_bundled_static_stage_is_the_same_unified_checkout(pinned_hopcan):
    upstream = pinned_hopcan.parent / "Static-Parameter-Identification"
    if not upstream.is_dir():
        pytest.skip("Only the dynamic subdirectory is installed")
    assert cal.PLAN.read_bytes() == (upstream / "results/hardware_rs/rs_hw_static_plan.csv").read_bytes()
    for path in (cal.UPSTREAM / "src").rglob("*.py"):
        assert path.read_bytes() == (upstream / path.relative_to(cal.UPSTREAM)).read_bytes()
    for name in rs_hopcan.SHARED_FILES:
        assert (cal.UPSTREAM / name).read_bytes() == (upstream / name).read_bytes()
        assert (cal.UPSTREAM / name).read_bytes() == (pinned_hopcan / name).read_bytes()


def test_dynamic_collector_uses_selected_checkout_config(tmp_path, pinned_hopcan):
    import shutil

    for name in dyn.FILES:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(pinned_hopcan / name, target)
    (tmp_path / rs_hopcan.RS_CONFIG).write_bytes(b"changed")
    with pytest.raises(ValueError, match="rebotRS.yaml"):
        dyn.verify_sources(tmp_path)


def test_preview_and_collector_use_same_plan_and_keep_validation(tmp_path, model, pinned_hopcan, monkeypatch, capsys):
    pytest.importorskip("scipy.signal")
    args = SimpleNamespace(hopcan_dir=pinned_hopcan, channel="fake", speed=1., fit_dynamic=None)
    previews = {}
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "DYNAMIC")

    def read_command(cmd):
        split = cmd[cmd.index("--split") + 1]
        path = Path(cmd[cmd.index("--traj") + 1])
        assert path.is_absolute() and pinned_hopcan not in path.parents
        assert cmd[cmd.index("--speed") + 1] == "1.0"
        return split, np.loadtxt(path, delimiter=",", skiprows=1)

    def check_workspace(directory):
        for name in (rs_hopcan.RS_CONFIG, "src/rebotArm_handle.py", "src/collect_hardware_dynamic.py"):
            assert (directory / name).read_bytes() == (pinned_hopcan / name).read_bytes()

    def preview(cmd, **kwargs):
        check_workspace(Path(kwargs["cwd"]))
        assert "--dry-run" in cmd
        split, plan = read_command(cmd)
        previews[split] = plan

    def recorded(channel, batch, cmd, source):
        check_workspace(source)
        assert channel == "fake" and "--dry-run" not in cmd
        split, plan = read_command(cmd)
        np.testing.assert_array_equal(plan, previews[split])
        (batch / "collector.log").write_text("[采集完成]\nfinish\n")
        q = plan[:, 1:]
        np.savez(batch / f"rs_{split}_real_records.npz", model="rs", split=split,
                 time=plan[:, 0], names=cal.JOINTS, qpos=q, qvel=q*0, tau=q*0, q_des=q)

    monkeypatch.setattr(dyn.subprocess, "run", preview)
    dyn.preview(args, model, cal.ENV)
    message = capsys.readouterr().out
    assert "SHA-256 校验通过" in message and str(pinned_hopcan) in message
    assert "PR #" not in message
    records = dyn.collect_dynamic(args, tmp_path, recorded)
    assert len(records) == 2
    train = previews["train"]
    assert train.shape == (3082, 7)
    assert train[-1, 0] == 61.62
    np.testing.assert_array_equal(train[[0, -1], 1:], 0)
    assert np.abs(np.diff(train[:, 1:], axis=0)).max() < .04
    for split in dyn.SPLITS:
        name = f"rs_{split}_traj.csv"
        assert (tmp_path / split / name).read_bytes() == (pinned_hopcan / "result/generate_traj" / name).read_bytes()
    inputs, flags = route.fit_inputs(pinned_hopcan, records, tmp_path)
    assert inputs == records and "diff" in flags


def test_different_recording_of_same_length_is_not_trimmed_by_index(tmp_path, pinned_hopcan, legacy_plan):
    records = [tmp_path / "train.npz", tmp_path / "val.npz"]
    q = legacy_plan[:, 1:]
    q[1800, 0] += .1
    np.savez(records[0], q_des=q)
    inputs, flags = route.fit_inputs(pinned_hopcan, records, tmp_path)
    assert inputs == records and "diff" in flags
    assert not (tmp_path / "preprocessing.json").exists()


def test_replacement_transition_mesh_and_reach(tmp_path, pinned_hopcan):
    from reBotArm_control_py.trajectory.collision import CollisionChecker

    plan = route.write_plan(pinned_hopcan, "train", tmp_path / "train.csv")
    guard = CollisionChecker(cal.load_cfg("rebotarm_rs.yaml")["urdf_path"])
    data = guard.model.createData()
    tip = guard.model.getFrameId("gripper_end")
    bridge = plan[1650:1901, 1:]
    for a, b in zip(bridge, bridge[1:]):
        assert guard.edge_clear(a, b)
    for q in bridge:
        pin.framesForwardKinematics(guard.model, data, np.r_[q, 0., 0.])
        xyz = data.oMf[tip].translation
        assert .15 <= np.linalg.norm(xyz[:2]) <= .50
        assert .12 <= xyz[2] <= .78


def test_fold_report_includes_both_links_and_rejects_recorded_contact(tmp_path, pinned_hopcan, legacy_plan):
    urdf = cal.load_cfg("rebotarm_rs.yaml")["urdf_path"]
    old = legacy_plan
    plan = route.write_plan(pinned_hopcan, "train", tmp_path / "train.csv")
    # The old commands themselves passed the contact test despite the
    # extremely small gap. Compare the same mesh pairs across the change.
    old_gap = route.inspect_fold(old[2058:2062, 1:], urdf)
    bridge = route.inspect_fold(plan[1650:1901, 1:], urdf)
    assert old_gap == pytest.approx(.001841, abs=.00001)
    assert bridge == pytest.approx(.152469, abs=.00001)
    assert route.inspect_fold(plan[:2, 1:], urdf) == pytest.approx(.100820, abs=.00001)
    # Encoder record 1780 in the original full-speed run, not a motion target.
    contact = np.array([-.96835458, .24275996, .64352441, -1.23029006, -.35627827, .77315032])
    with pytest.raises(ValueError, match="碰撞"):
        route.inspect_fold(np.vstack([old[1780, 1:], contact]), urdf)


@pytest.mark.parametrize("speed", [.5, 1.])
def test_legacy_fit_removes_contact_before_filtering(tmp_path, pinned_hopcan, legacy_plan, speed):
    pytest.importorskip("scipy.signal")
    records = []
    for split in dyn.SPLITS:
        plan = legacy_plan if split == "train" else route.write_plan(pinned_hopcan, split, tmp_path / "val.csv")
        q = plan[:, 1:]
        pos = np.zeros_like(q)
        tau = np.zeros_like(q)
        if split == "train":
            # A discontinuity separates the two retained runs. Any filtering,
            # interpolation or differentiation across it produces a false spike.
            pos[1651:2300] = 400
            tau[1651:2300] = 200
            pos[2300:] = 1
        records.append(tmp_path / (split + ".npz"))
        np.savez(records[-1], time=plan[:, 0]/speed, q_des=q, qpos=pos, tau=tau)
    (train, val), flags = route.fit_inputs(pinned_hopcan, records, tmp_path)
    assert "raw" in flags
    with np.load(train) as z:
        assert z["block_lengths"].tolist() == [1451, 982]
        assert not np.any((z["source_time"] * speed > 33) & (z["source_time"] * speed < 46))
        np.testing.assert_allclose(z["qvel"], 0, atol=1e-8)
        np.testing.assert_allclose(z["qacc"], 0, atol=1e-7)
        np.testing.assert_array_equal(z["tau"], 0.)
        np.testing.assert_allclose(z["qpos"][1451:], 1, atol=1e-8)
    with np.load(val) as z:
        assert z["block_lengths"].tolist() == [1190]
    info = json.loads((tmp_path / "preprocessing.json").read_text())
    assert info["excluded_train_indices_inclusive"] == [1651, 2299]
    with np.load(records[0]) as source:
        assert source["tau"][2000, 0] == 200


def test_dynamic_records_must_match_split_and_complete_trajectory(tmp_path):
    data = np.zeros((301, 6))
    path = tmp_path / "val.npz"
    np.savez(path, model="rs", split="val", time=np.arange(301) * .02,
             names=cal.JOINTS, qpos=data, qvel=data, tau=data, q_des=data)
    dyn.check_records(path, "val", data)
    with pytest.raises(ValueError, match="训练|train"):
        dyn.check_records(path, "train")
    with pytest.raises(ValueError, match="未完成"):
        dyn.check_records(path, "val", data[:-1])


def test_all_dry_run_does_not_collect(tmp_path, monkeypatch):
    preview = Mock()
    monkeypatch.setattr(dyn, "preview", preview)
    monkeypatch.setattr(cal, "run_motion", lambda *_: pytest.fail("attempted motion"))
    monkeypatch.setattr(cal, "collect", lambda *_: pytest.fail("attempted collection"))
    monkeypatch.setattr(sys, "argv", ["13", "--all", "--dry-run", "--output", str(tmp_path / "test.npz")])
    assert cal.main() == 0
    preview.assert_called_once()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["--dynamic", "--all"])
def test_dynamic_uses_selected_gravity(tmp_path, mode, monkeypatch):
    monkeypatch.setattr(cal, "ROOT", tmp_path)
    monkeypatch.setattr(dyn, "preview", Mock())
    monkeypatch.setattr(cal, "collect", Mock(return_value=[]))
    sample = BUILTIN.parent / "rs_static_112.npz"
    monkeypatch.setattr(cal, "fit", lambda pairs, results, out, model: out.write_bytes(sample.read_bytes()))
    monkeypatch.setattr(dyn, "collect_dynamic", Mock(return_value=[]))
    def check(args, model, gravity, records, folder, output, env):
        assert gravity.read_bytes() == (sample if mode == "--all" else BUILTIN).read_bytes()
        assert output == tmp_path / "calibration" / "rs" / FUSED_NAME
    check = Mock(side_effect=check)
    monkeypatch.setattr(dyn, "fit_dynamic", check)
    monkeypatch.setattr(sys, "argv", ["13", mode])
    assert cal.main() == 0
    check.assert_called_once()
    assert cal.collect.call_count == int(mode == "--all")


def test_hopcan_offline_roundtrip_when_installed(tmp_path, model):
    """Use only explicitly supplied upstream fixtures. Never issue collector commands."""
    data = dyn.HOPCAN_DIR / "result/hardware_rs"
    records = [data / f"rs_{split}_real_records.npz" for split in dyn.SPLITS]
    if not all(p.is_file() for p in records):
        pytest.skip("Hopcan dynamic reference datasets not installed")
    pytest.importorskip("scipy.signal")
    args = SimpleNamespace(hopcan_dir=dyn.HOPCAN_DIR)
    result = tmp_path / "check.npz"
    dyn.fit_dynamic(args, model, BUILTIN, records, tmp_path, result, cal.ENV)
    fused, gravity, _ = load_fused_rs_model(model, result)
    expected = load_rs_static_gravity(model, "static-121")
    native = cal.load_robot_model(cal.load_cfg("rebotarm_rs.yaml")["urdf_path"])
    portable = tmp_path / "portable"
    portable.mkdir()
    urdf = result.with_suffix(".urdf").rename(portable / "arm.urdf")
    restored, static, kind, _ = load_rs_urdf(native, urdf)
    assert kind == "fused"
    assert pin.buildModelFromUrdf(str(urdf)).nq == 6
    data = restored.createData()
    for rows in cal.read_routes().values():
        for row in rows:
            q = np.array([float(row["q_" + name]) for name in cal.JOINTS])
            np.testing.assert_array_equal(gravity(q), expected(q))
            np.testing.assert_array_equal(static(q), expected(q))
            mass = pin.crba(fused, fused.createData(), q)
            assert np.linalg.eigvalsh(mass).min() > 0
            np.testing.assert_array_equal(pin.crba(restored, data, q), mass)


def test_unified_hopcan_reference_exports(tmp_path, model, pinned_hopcan):
    """The current example's QR pivots and official frames differ from static-121."""
    import xml.etree.ElementTree as ET

    data = pinned_hopcan / "result"
    static = data / "static_id/id_rs/real/rs_static_robust_wls.npz"
    fused = data / "ident_rs_real" / FUSED_NAME
    if not static.is_file() or not fused.is_file():
        pytest.skip("Upstream RS reference parameters unavailable")
    native = cal.load_robot_model(cal.load_cfg("rebotarm_rs.yaml")["urdf_path"])
    nominal = pin.buildModelFromUrdf(str(pinned_hopcan / "reBot-B601-RS_fixend/urdf/ReBot_Arm_RS_sim.urdf"))
    q = np.array([.2, .9, 1.3, -.2, .5, -.8])
    with np.load(static) as fit:
        idx = fit["idx_g"]
        reg = pin.computeJointTorqueRegressor(nominal, nominal.createData(), q, np.zeros(6), np.zeros(6))
        expected = reg[:, 10 * (idx // 4) + idx % 4] @ fit["pi_hat"][:10] + fit["offset"]
    for source in (static, fused):
        target = tmp_path / source.with_suffix(".urdf").name
        cal.publish(model, source, target, cal.ENV, hopcan=pinned_hopcan if source == fused else None)
        xml = ET.parse(target)
        assert not xml.findall(".//mesh")
        assert xml.find("rebot_identification").get("static_frame") == "step"
        base = "link[@name='base_link']/inertial/mass"
        assert xml.find(base).attrib == ET.parse(pinned_hopcan / rs_hopcan.RS_URDF).find(base).attrib
        origin = xml.find("joint[@name='joint1']/origin")
        np.testing.assert_allclose(np.fromstring(origin.get("xyz"), sep=" "), [0, 0, .075])
        _, gravity, _, _ = load_rs_urdf(native, target)
        np.testing.assert_allclose(gravity(q), expected, atol=1e-12, rtol=0)
