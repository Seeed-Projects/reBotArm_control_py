import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
import pytest
import yaml

from reBotArm_control_py.dynamics.identified_rs import DEFAULT_RS_IDENTIFICATION, load_identified_rs_model
from reBotArm_control_py.dynamics.static_rs import load_rs_static_gravity
from reBotArm_control_py.kinematics import load_robot_model


def test_identified_dynamics_match_export_with_native_tool_and_limits():
    native = load_robot_model("urdf/RS/urdf/ReBot_Arm_RS.urdf")
    cfg = yaml.safe_load(DEFAULT_RS_IDENTIFICATION.read_text())
    source = pin.buildModelFromUrdf(str(DEFAULT_RS_IDENTIFICATION.parent / cfg["calibrated_urdf"]))
    model = load_identified_rs_model(native)
    data, sd, nd = model.createData(), source.createData(), native.createData()
    assert native.nq == 8 and model.nq == 6
    for field in ("lowerPositionLimit", "upperPositionLimit", "effortLimit"):
        np.testing.assert_array_equal(getattr(model, field), getattr(native, field)[:6])
    rotor = [j["armature_kg_m2"] for j in cfg["joints"]]
    for q in (np.zeros(6), np.array([-.3, .7, 1.1, -.4, .5, 2.])):
        np.testing.assert_allclose(pin.computeGeneralizedGravity(model, data, q),
                                   pin.computeGeneralizedGravity(source, sd, q), atol=1e-12)
        np.testing.assert_allclose(pin.crba(model, data, q), pin.crba(source, sd, q) + np.diag(rotor), atol=1e-12)
        pin.framesForwardKinematics(native, nd, np.r_[q, 0., 0.])
        pin.framesForwardKinematics(model, data, q)
        assert data.oMf[model.getFrameId("gripper_end")].isApprox(nd.oMf[native.getFrameId("gripper_end")])


def test_custom_export_rejects_flipped_axis(tmp_path):
    cfg = yaml.safe_load(DEFAULT_RS_IDENTIFICATION.read_text())
    urdf = ET.parse(DEFAULT_RS_IDENTIFICATION.parent / cfg["calibrated_urdf"])
    urdf.find(".//joint[@name='joint4']/axis").set("xyz", "0 0 1")
    urdf.write(tmp_path / "custom.urdf")
    cfg["calibrated_urdf"] = "custom.urdf"
    export = tmp_path / "joint_dynamics.yaml"
    export.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="joint4"):
        load_identified_rs_model(load_robot_model("urdf/RS/urdf/ReBot_Arm_RS.urdf"), export)


@pytest.mark.parametrize("variant, expected", [
    ("static", [.0059718157, 4.8495039598, 2.9934216968, 1.8712742733, -.0401760520, .0007200497]),
    ("static-121", [.0300929664, 4.8408056232, 2.9538964114, 1.8377205160, -.0402801417, .0042841284]),
    ("static-no-offset", [0., 4.7961942912, 3.0549371593, 1.8700356265, -.0396047081, -.0012360259]),
])
def test_static_rs_matches_hopcan_at_drift_pose_without_changing_inertia(variant, expected):
    # Reference from hopcan make_gravity with the corresponding fit.
    q = np.radians([1.8, 25., 82., -29.5, 5., -1.45])
    model = load_identified_rs_model(load_robot_model("urdf/RS/urdf/ReBot_Arm_RS.urdf"))
    data = model.createData()
    mass = pin.crba(model, data, q).copy()
    gravity = load_rs_static_gravity(model, variant)
    np.testing.assert_allclose(gravity(q), expected, atol=1e-9, rtol=0.)
    np.testing.assert_array_equal(pin.crba(model, data, q), mass)


def test_static_rs_fails_closed_on_wrong_gripper_or_changed_fit(tmp_path, monkeypatch):
    from reBotArm_control_py.dynamics import static_rs

    native = load_robot_model("urdf/RS/urdf/ReBot_Arm_RS.urdf")
    with pytest.raises(ValueError, match="六轴"):
        load_rs_static_gravity(native)
    monkeypatch.setattr(static_rs, "DEFAULT_RS_IDENTIFICATION", tmp_path / "joint_dynamics.yaml")
    (tmp_path / "rs_static_112.npz").write_bytes(b"bad data")
    with pytest.raises(ValueError, match="校验失败"):
        load_rs_static_gravity(load_identified_rs_model(native))
