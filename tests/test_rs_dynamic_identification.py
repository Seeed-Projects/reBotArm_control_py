"""RS two-stage identification regression tests. No physical CAN required."""
import importlib
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pinocchio as pin
import pytest

from example import rs_dynamic_identification as dyn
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
    monkeypatch.setattr(dyn, "verify_sources", lambda _: None)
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
