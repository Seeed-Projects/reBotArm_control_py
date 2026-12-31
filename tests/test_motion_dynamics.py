"""Numerically independent Hopcan-format fixtures. No real motor fit is bundled here."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
import pytest

from reBotArm_control_py.dynamics import Compensation, MotionDynamics
from reBotArm_control_py.kinematics import load_robot_model

ROOT = Path(__file__).resolve().parents[1]
ZERO = np.zeros(6)


def _numbers(array):
    return " ".join(map(str, array))


@pytest.fixture(params=["rs", "dm"])
def arm(request, tmp_path):
    """Turn the SDK geometry into an independent six-body fixed gripper file."""
    variant = request.param
    v = variant.upper()
    path = ROOT / "urdf" / v / "urdf" / f"ReBot_Arm_{v}.urdf"
    control = load_robot_model(path)
    closed = pin.buildReducedModel(control, [7, 8], pin.neutral(control))
    description = ET.parse(path)
    root = ET.Element("robot", name="ReBot_Arm_RS_sim" if v == "RS" else "reBot-DevArm_fixend")
    root.append(description.find("link[@name='base_link']"))
    for i in range(1, 7):
        body = closed.inertias[i]
        link = ET.SubElement(root, "link", name=f"link{i}")
        inertia = ET.SubElement(link, "inertial")
        ET.SubElement(inertia, "mass", value=str(body.mass))
        ET.SubElement(inertia, "origin", xyz=_numbers(body.lever))
        ET.SubElement(inertia, "inertia", {
            f"i{a}{b}": str(body.inertia[j, k])
            for j, a in enumerate("xyz") for k, b in enumerate("xyz") if j <= k
        })
        joint = description.find(f"joint[@name='joint{i}']")
        for dyn in joint.findall("dynamics"):
            joint.remove(dyn)
        ET.SubElement(joint, "dynamics", damping=".2", friction=".12")
        root.append(joint)
    tool = description.find("joint[@type='fixed']")
    tool.set("name", "end_joint")
    tool.find("child").set("link", "end_link")
    root.append(tool)
    ET.SubElement(root, "link", name="end_link")
    export = tmp_path / "identified.urdf"
    ET.ElementTree(root).write(export)
    return variant, control, closed, export


def _basis(matrix):
    keep = []
    for i in range(matrix.shape[1]):
        if np.linalg.matrix_rank(matrix[:, keep + [i]], tol=1.e-8) > len(keep):
            keep.append(i)
    return np.array(keep)


def _fits(variant, m):
    rng = np.random.default_rng(601)
    data = m.createData()
    static, dynamic = [], []
    for q in rng.uniform(m.lowerPositionLimit, m.upperPositionLimit, (32, 6)):
        gravity = pin.computeJointTorqueRegressor(m, data, q, ZERO, ZERO).copy()
        static.append(gravity)
        dynamic.append(pin.computeJointTorqueRegressor(m, data, q, *rng.normal(size=(2, 6))) - gravity)
    yg, yd = np.vstack(static), np.vstack(dynamic)
    pi = np.concatenate([b.toDynamicParameters() for b in m.inertias[1:]])
    idx = np.array([10*i+j for i in range(6) for j in range(4)])
    g = _basis(yg[:, idx])
    weights = np.linalg.lstsq(yg[:, idx[g]], yg @ pi, rcond=None)[0]
    base = _basis(yd)
    dep = np.setdiff1d(np.arange(60), base)
    kd = np.linalg.lstsq(yd[:, base], yd[:, dep], rcond=None)[0]
    beta = pi[base] + kd @ pi[dep]
    assert (len(g), len(base)) == (10, 36)
    offset = np.arange(6) * .01
    common = dict(joint_names=list(m.names)[1:], param_mode="base", data_source="hardware_static",
                  idx_g=g, idx_f=np.zeros(0, dtype=int), pi_hat=np.r_[weights, offset],
                  pi_true_b=np.r_[pi[idx[g]], ZERO], offset=offset, has_offset=True, f_c_static=np.ones(6))
    fv, fc, bias = np.full(6, .2), np.full(6, .12), np.full(6, .02)
    full = dict(model=variant, mode="real", two_stage=True, dynamic_only_regressor=True,
                pi_phys=pi, base_cols=base, dep_cols=dep, Kd=kd, beta_cad=beta, beta_inertial=beta,
                fv=fv, fc=fc, coulomb_v0=.05, include_friction=True, bias=bias, include_bias=True,
                theta_hat=np.r_[beta, fv, fc, bias], static_idx_g=g, static_pi_g=weights,
                static_offset=offset, static_has_offset=True)
    return common, full


def test_all_gravity_and_dynamic_terms_once(arm, tmp_path):
    variant, control, closed, export = arm
    saved = control.copy()
    static, dynamic = _fits(variant, closed)
    s, d = tmp_path / "static.npz", tmp_path / "two_stage.npz"
    np.savez(s, **static)
    np.savez(d, **dynamic)
    q = .35 * (closed.lowerPositionLimit + closed.upperPositionLimit)
    v = np.linspace(-.4, .4, 6)
    a = np.linspace(.05, 1., 6)
    data = closed.createData()
    truth = pin.rnea(closed, data, q, v, a).copy()
    g = pin.computeGeneralizedGravity(closed, data, q).copy()
    friction = .2 * v + .12 * np.tanh(v / .05)
    for u, p, extra in ((None, None, ZERO), (export, None, ZERO), (None, s, static["offset"]),
                        (export, s, static["offset"]), (export, d, static["offset"] + dynamic["bias"])):
        fit = MotionDynamics(control, u, p)
        np.testing.assert_allclose(fit.gravity(q), g + extra, atol=1.e-10)
        np.testing.assert_allclose(fit.torque(q, q, v, a), truth + extra + (friction if u else ZERO),
                                   atol=1.e-10)
        np.testing.assert_allclose(fit.torque(q, q, v, a, gravity=False),
                                   truth - g + (friction if u else ZERO), atol=1.e-10)
        np.testing.assert_array_equal(fit.friction(ZERO), ZERO)
        np.testing.assert_allclose(fit.friction(v), -fit.friction(-v))
        assert np.max(abs(fit.friction(np.full(6, 1.e-9)))) < 1.e-7
        assert bool(fit.urdf_sha256) == bool(u) and bool(fit.npz_sha256) == bool(p)
    assert control.nq == 8
    np.testing.assert_array_equal(control.lowerPositionLimit, saved.lowerPositionLimit)
    for x, y in zip(control.inertias, saved.inertias):
        np.testing.assert_allclose(x.toDynamicParameters(), y.toDynamicParameters())
    # A point load changes the same torques with or without a separate static fit.
    for p in (None, s, d):
        settings = Compensation(payload_kg=.15)
        loaded = MotionDynamics(control, export, p, compensation=settings)
        unloaded = MotionDynamics(control, export, p)
        frame = closed.getFrameId("gripper_end" if variant == "rs" else "end_link")
        jac = pin.computeFrameJacobian(closed, data, q, frame, pin.LOCAL_WORLD_ALIGNED)
        np.testing.assert_allclose(loaded.gravity(q) - unloaded.gravity(q), jac[2] * .15 * 9.81, atol=1.e-9)


def test_reject_damaged_or_cross_arm_npz(arm, tmp_path):
    variant, control, closed, export = arm
    static, full = _fits(variant, closed)
    archive = tmp_path / "fit.npz"
    np.savez(archive, **full)
    with pytest.raises(ValueError, match="Pair"):
        MotionDynamics(control, identified_npz=archive)
    for fit, replacements in (
        (static, dict(pi_true_b=static["pi_true_b"] + .01)),
        (static, dict(idx_g=np.arange(10))), (static, dict(joint_names=list(reversed(static["joint_names"])))),
        (static, dict(idx_f=np.arange(3))), (static, dict(offset=np.full(6, np.nan))),
        (full, dict(model="dm" if variant == "rs" else "rs")), (full, dict(mode=["real"])),
        (full, dict(Kd=-full["Kd"])), (full, dict(beta_cad=full["beta_cad"]+.01)),
        (full, dict(fv=ZERO, theta_hat=np.r_[full["beta_inertial"], ZERO, full["fc"], full["bias"]])),
        (full, dict(pi_phys=full["pi_phys"] + .012)), (full, dict(base_cols=np.zeros(36, dtype=int))),
        (full, dict(static_pi_g=full["static_pi_g"]+2.)), (full, dict(coulomb_v0=0.)),
        (full, dict(include_bias=False)), (full, dict(include_friction=False)), (full, dict(extra=np.inf)),
        (full, dict(extra=np.array([None], dtype=object))),
    ):
        np.savez(archive, **(fit | replacements))
        with pytest.raises(ValueError):
            MotionDynamics(control, export, archive)


def test_optional_terms_limits_and_measured_gravity(arm):
    _, control, _, export = arm
    xml = ET.parse(export)
    ripple = ET.SubElement(xml.find("joint"), "torque_ripple", offset_nm="-.02")
    ET.SubElement(ripple, "harmonic", order="12", cos_nm=".22", sin_nm=".1")
    xml.write(export)
    settings = Compensation(inverse_dynamics=False, friction_scale=0., ripple_scale=.5)
    model = MotionDynamics(control, export, compensation=settings)
    q = ZERO + .1
    tau = model.torque(ZERO, q, q, q) - model.gravity(ZERO)
    np.testing.assert_allclose(tau, [.1, 0, 0, 0, 0, 0], atol=1.e-10)
    limited = MotionDynamics(control, export, compensation=Compensation(torque_limit=.05))
    assert np.max(abs(limited.torque(q, q, q, q))) == .05
    with pytest.raises(ValueError):
        model.torque(q, q, q, ZERO + np.nan)
    with pytest.raises(ValueError):
        MotionDynamics(control, compensation=settings)


def test_reject_bad_urdf_before_controller_start(arm):
    _, control, _, export = arm
    original = export.read_bytes()
    for tag, attribute, value in (
        (".", "name", "wrong model"), ("joint", "name", "joint2"),
        ("joint/axis", "xyz", "1 0 0"), ("joint/origin", "rpy", "1 0 0"),
        ("joint/limit", "lower", "-9"), ("joint/parent", "link", "link2"),
        ("joint/dynamics", "friction", "-.1"), ("joint/dynamics", "damping", "inf"),
        ("joint[@name='end_joint']/origin", "xyz", "0 0 .1"),
        ("link[@name='link2']/inertial/inertia", "ixx", ".15"),
        ("link[@name='link2']/inertial/inertia", "iyy", "-.0001"),
        ("link[@name='link6']/inertial/mass", "value", "nan"),
        ("link[@name='link4']/inertial/mass", "value", "0"),
        ("link[@name='link1']/inertial/origin", "xyz", "0 0 2"),
    ):
        root = ET.fromstring(original)
        root.find(tag).set(attribute, value)
        ET.ElementTree(root).write(export)
        with pytest.raises(ValueError):
            MotionDynamics(control, export)
    root = ET.fromstring(original)
    ET.SubElement(root.find("link[@name='end_link']"), "inertial")
    ET.ElementTree(root).write(export)
    with pytest.raises(ValueError, match="Duplicate"):
        MotionDynamics(control, export)
    export.write_text("<!DOCTYPE robot><robot/>")
    with pytest.raises(ValueError):
        MotionDynamics(control, export)


@pytest.mark.parametrize("kwargs", [
    dict(friction_scale=np.inf), dict(hold_integral_rate=-1.), dict(tracking_integral_rate=-1),
    dict(ripple_scale=-.1), dict(friction_speed=0.), dict(torque_limit=[1., 2.]),
    dict(torque_limit=np.nan), dict(payload_kg=-.1), dict(inverse_dynamics=1),
])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        Compensation(**kwargs)


def test_adjustable_scales_keep_torque_limits(arm):
    _, control, _, export = arm
    xml = ET.parse(export)
    ET.SubElement(xml.find("joint"), "torque_ripple", offset_nm=".02")
    xml.write(export)
    settings = Compensation(hold_integral_rate=4., tracking_integral_rate=3.,
                            friction_scale=2., ripple_scale=1.1, torque_limit=.05)
    provider = MotionDynamics(control, export, compensation=settings)
    torque = provider.torque(ZERO, ZERO, np.ones(6), ZERO)
    assert np.max(abs(torque)) <= .05


def test_per_joint_friction_and_invalid_direct_inputs(arm):
    _, control, _, export = arm
    scales = [0., .5, 1., .2, .8, .1]
    speeds = [.01, .02, .03, .04, .05, .06]
    settings = Compensation(friction_scale=scales, friction_speed=speeds)
    provider = MotionDynamics(control, export, compensation=settings)
    v = np.linspace(-.1, .1, 6)
    expected = np.asarray(scales) * (.2 * v + .12 * np.tanh(v / speeds))
    scales[0] = 2.
    speeds[1] = 0.
    np.testing.assert_allclose(provider.friction(v.tolist()), expected)
    np.testing.assert_allclose(provider.torque([0.]*6, [0.]*6, [0.]*6, [0.]*6), provider.gravity(ZERO))
    for f in (provider.gravity, provider.friction):
        for bad in ([0.]*5, np.array([np.nan]*6), np.zeros((6, 1))):
            with pytest.raises(ValueError):
                f(bad)
    for opts in (dict(friction_scale=[-1., 0., 0., 0., 0., 0.]), dict(friction_speed=speeds), dict(friction_speed=[1.])):
        with pytest.raises(ValueError):
            Compensation(**opts)


def test_small_tracking_correction_uses_whole_path_speed_and_relative_velocity():
    from reBotArm_control_py.controllers.hold_trim import HoldTrim
    from reBotArm_control_py.trajectory.stream import ARRIVAL_SPEED

    def tick(peak, ref, actual, settings=Compensation()):
        trim = HoldTrim(settings, np.ones(6) * 10., True, "dm")
        return trim.update(.002, False, np.full(6, .001), np.full(6, actual),
                           np.full(6, 100.), ZERO, np.full(6, ref), peak)

    # The 1 mrad residual lies inside the normal tracking dead band. A slow
    # move still corrects it, but a reversal within a fast move does not.
    fine = tick(.004, .003, .003)
    assert np.all(fine > 0.)
    np.testing.assert_array_equal(fine, tick(.004, 0., 0.))
    assert np.all(tick(.004, .003, .004) < fine)
    np.testing.assert_array_equal(tick(.6, 0., 0.), ZERO)
    np.testing.assert_array_equal(tick(ARRIVAL_SPEED, 0., 0.), ZERO)
    np.testing.assert_array_equal(tick(.004, .003, .003, Compensation(tracking_integral_rate=0.)), ZERO)
    np.testing.assert_array_equal(tick(.004, .003, .003, Compensation(hold_integral_rate=0.)), ZERO)


def test_fine_tracking_preserves_existing_load_correction_and_torque_bound():
    from reBotArm_control_py.controllers.hold_trim import HoldTrim

    trim = HoldTrim(Compensation(), np.ones(6) * 2., True, "rs")
    kp = np.full(6, 150.)
    for _ in range(300):
        value = trim.update(.002, False, np.full(6, .01), ZERO, kp, ZERO, ZERO, .001)
    np.testing.assert_allclose(value, np.full(6, .24))
    for _ in range(300):
        value = trim.update(.002, False, ZERO, ZERO, kp, ZERO, ZERO, .001)
    assert np.all((value > .239) & (value <= .24))
    # A sustained ordinary move with no residual slowly releases the trim.
    for _ in range(300):
        after = trim.update(.002, False, ZERO, ZERO, kp, ZERO, ZERO, .3)
    assert np.all(after < .9 * value)



def test_rs_example13_urdf_gravity_once_and_no_geometry_changes(tmp_path):
    import csv
    from reBotArm_control_py.dynamics.rs_urdf import load_rs_urdf

    path = ROOT / "urdf/RS/identified/ReBot_Arm_RS_121.urdf"
    control = load_robot_model(ROOT / "urdf/RS/urdf/ReBot_Arm_RS.urdf")
    nominal = MotionDynamics(control)
    model, gravity, kind, digest = load_rs_urdf(control, path)
    dyn = MotionDynamics(control, path)
    assert dyn.urdf_kind == "rs-static" and kind == "static" and dyn.urdf_sha256 == digest
    assert dyn.npz_sha256 is None and nominal.urdf_kind is None
    assert dyn.model.existFrame("gripper_end") and control.nq == 8
    np.testing.assert_array_equal(dyn.model.upperPositionLimit, control.upperPositionLimit[:6])
    np.testing.assert_array_equal(dyn.model.lowerPositionLimit, control.lowerPositionLimit[:6])
    with (ROOT / "example/data/rs_static_121.csv").open() as data:
        poses = {r["pose_id"]: np.array([float(r[f"q_joint{i}"]) for i in range(1, 7)])
                 for r in csv.DictReader(data) if r["pose_id"] != "0"}
    assert len(poses) == 121
    expected, actual = model.createData(), dyn.model.createData()
    for q in poses.values():
        np.testing.assert_array_equal(dyn.gravity(q), gravity(q))
        np.testing.assert_array_equal(dyn.torque(q, q, ZERO, ZERO), gravity(q))
        np.testing.assert_array_equal(pin.crba(dyn.model, actual, q), pin.crba(model, expected, q))
    load = Compensation(payload_kg=.1)
    a, b = MotionDynamics(control, path, compensation=load), MotionDynamics(control, compensation=load)
    for q in list(poses.values())[::15]:
        np.testing.assert_allclose(a.gravity(q) - dyn.gravity(q), b.gravity(q) - nominal.gravity(q), atol=1e-12)
    with pytest.raises(ValueError, match="NPZ"):
        MotionDynamics(control, path, tmp_path / "must-not-be-read.npz")
    dm = load_robot_model(ROOT / "urdf/DM/urdf/ReBot_Arm_DM.urdf")
    with pytest.raises(ValueError, match="DM"):
        MotionDynamics(dm, path)
    damaged = tmp_path / "bad.urdf"
    damaged.write_text(path.read_text().replace("<static_offset>", "<static_offset>1 "))
    with pytest.raises(ValueError, match="校验失败"):
        MotionDynamics(control, damaged)
