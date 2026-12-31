"""Offline single-file export, transfer and fail-closed loading."""
import importlib
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
import pytest

from example.rs_urdf_export import publish
from reBotArm_control_py.dynamics import rs_urdf, static_rs
from reBotArm_control_py.dynamics.static_rs import STATIC_RS_FITS, load_rs_static_gravity

cal = importlib.import_module("example.13_rs_gravity_identification")
BUILTIN = cal.DEFAULT_RS_IDENTIFICATION.parent


@pytest.fixture
def native():
    return cal.load_robot_model(cal.load_cfg("rebotarm_rs.yaml")["urdf_path"])


@pytest.mark.parametrize("variant", list(STATIC_RS_FITS))
def test_portable_static_urdf(tmp_path, native, monkeypatch, variant):
    model = cal.load_identified_rs_model(native)
    reference = load_rs_static_gravity(model, variant)
    filename, _ = STATIC_RS_FITS[variant]
    path = tmp_path / "only.urdf"
    publish(model, BUILTIN / filename, path, cal.ENV)
    if variant == "static-121":
        assert path.read_bytes() == (BUILTIN / "ReBot_Arm_RS_121.urdf").read_bytes()
    assert list(tmp_path.iterdir()) == [path]
    assert pin.buildModelFromUrdf(str(path)).nq == 6
    assert ".npz" not in path.read_text() and ".yaml" not in path.read_text()
    with np.load(BUILTIN / filename) as f:
        offset = ET.parse(path).findtext("rebot_identification/static_offset")
        np.testing.assert_array_equal(np.array(offset.split(), dtype=float), f["offset"])
    monkeypatch.setattr(static_rs, "DEFAULT_RS_IDENTIFICATION", tmp_path / "missing.yaml")
    monkeypatch.setattr(rs_urdf, "TEMPLATE", tmp_path / "missing.urdf")
    monkeypatch.setattr(np, "load", lambda *_a, **_kw: pytest.fail("unexpected NPZ dependency"))
    restored, gravity, kind, _ = rs_urdf.load_rs_urdf(native, path)
    assert kind == "static"
    np.testing.assert_array_equal(restored.armature, model.armature)
    np.testing.assert_array_equal(restored.lowerPositionLimit, native.lowerPositionLimit[:6])
    poses = {int(r["pose_id"]): np.array([float(r[f"q_{j}"]) for j in cal.JOINTS])
             for rows in cal.read_routes().values() for r in rows if r["pose_id"] != "0"}
    assert set(poses) == cal.TARGETS
    d1, d2 = restored.createData(), model.createData()
    for q in poses.values():
        np.testing.assert_array_equal(gravity(q), reference(q))
        np.testing.assert_array_equal(pin.crba(restored, d1, q), pin.crba(model, d2, q))


def test_urdf_cli_conversion_and_exclusive_selection(tmp_path):
    path = tmp_path / "calibrated.urdf"
    cmd = [sys.executable, cal.__file__, "--export-urdf", "--output", str(path)]
    subprocess.run(cmd, check=True)
    exported = path.read_bytes()
    assert subprocess.run(cmd, capture_output=True).returncode == 1
    assert path.read_bytes() == exported
    for script in ("11_rs_hand_guided_damping.py", "12_rs_cartesian_impedance.py"):
        cmd = [sys.executable, str(Path(cal.__file__).with_name(script)), "--dry-run", "--urdf", str(path)]
        assert "urdf-static-" in subprocess.check_output(cmd, text=True)
        assert subprocess.run(cmd + ["--gravity-model", "static"], capture_output=True).returncode == 2


def test_missing_extension_corruption_and_mismatched_chain(tmp_path, native):
    with pytest.raises(ValueError, match="普通 URDF"):
        rs_urdf.load_rs_urdf(native, rs_urdf.TEMPLATE)
    path = tmp_path / "verified.urdf"
    publish(cal.load_identified_rs_model(native), BUILTIN / "rs_static_121.npz", path, cal.ENV)
    root = ET.parse(path).getroot()
    ext = root.find(rs_urdf.TAG)
    bias = ext.find("static_offset")
    saved = bias.text
    bias.text = "0 0 0 0 0 0"
    ET.ElementTree(root).write(path)
    with pytest.raises(ValueError, match="校验失败"):
        rs_urdf.load_rs_urdf(native, path)
    bias.text = saved
    root.find("joint[@name='joint4']/axis").set("xyz", "0 0 1")
    ext.attrib.pop("sha256")
    ext.set("sha256", rs_urdf._checksum(root))
    ET.ElementTree(root).write(path)
    with pytest.raises(ValueError, match="joint4"):
        rs_urdf.load_rs_urdf(native, path)
