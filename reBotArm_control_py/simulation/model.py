"""Build the simulation plant from the same URDF as the SDK, without ROS.

MuJoCo imports all URDF meshes as convex hulls. This would create fictitious
contacts in the folded arm. The separate Coal monitor uses the original
collision surfaces. These plants model free-space motion, not contact forces.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pinocchio as pin

from ..kinematics import _resolve_urdf


def _inertia(link, mass, com, tensor):
    element = ET.SubElement(link, "inertial")
    ET.SubElement(element, "mass", value=str(mass))
    ET.SubElement(element, "origin", xyz=" ".join(map(str, com)), rpy="0 0 0")
    ET.SubElement(element, "inertia", {
        "i" + "xyz"[i] + "xyz"[j]: str(tensor[i, j])
        for i in range(3) for j in range(i, 3)
    })


def make_plant(urdf, *, fingers=False, dynamics=None, payload_kg=0., visuals=False):
    """Read only the official geometry. Optional 6-axis inertias already include the tool."""
    path = Path(_resolve_urdf(urdf)[0]).resolve()
    root = ET.parse(path).getroot()
    if not np.isfinite(payload_kg) or payload_kg < 0:
        raise ValueError("Expected nonnegative payload mass")
    if dynamics is not None and (fingers or dynamics.nq != 6 or dynamics.nv != 6):
        raise ValueError("A fixed-tool fit requires a six-axis plant")
    compiler = ET.SubElement(ET.SubElement(root, "mujoco"), "compiler")
    compiler.attrib.update(fusestatic="false", discardvisual=str(not visuals).lower(), strippath="false")
    for link in root.findall("link"):
        for collision in link.findall("collision"):
            link.remove(collision)
        for visual in link.findall("visual"):
            if not visuals:
                link.remove(visual)
                continue
            for mesh in visual.iter("mesh"):
                mesh.set("filename", str((path.parent / mesh.attrib["filename"]).resolve(strict=True)))
        name = link.get("name")
        if dynamics is not None and name != "base_link":
            for inertia in link.findall("inertial"):
                link.remove(inertia)
            if name in (f"link{i}" for i in range(1, 7)):
                body = dynamics.inertias[int(name[-1])]
                _inertia(link, body.mass, body.lever, body.inertia)
    for joint in root.findall("joint"):
        if joint.get("name") == "pinion_joint" or (not fingers and joint.get("type") == "prismatic"):
            joint.set("type", "fixed")
            for tag in ("mimic", "axis", "limit"):
                if joint.find(tag) is not None:
                    joint.remove(joint.find(tag))
    if payload_kg:
        tcp = "gripper_end" if root.find("link[@name='gripper_end']") is not None else "end_link"
        payload = ET.SubElement(root, "link", name="payload")
        _inertia(payload, payload_kg, (0, 0, 0), np.eye(3) * .4 * payload_kg * .025**2)
        joint = ET.SubElement(root, "joint", name="payload_joint", type="fixed")
        ET.SubElement(joint, "parent", link=tcp)
        ET.SubElement(joint, "child", link="payload")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if model.nq != (8 if fingers else 6) or model.nv != model.nq:
        raise ValueError("Unexpected MuJoCo joint mapping")
    return model


def compare_engines(urdf, model, tcp, *, samples=32):
    """Check both finger slides and all six axes against independent MuJoCo URDF import."""
    plant = make_plant(urdf, fingers=True)
    sim, data = mj.MjData(plant), model.createData()
    if [plant.joint(i).name for i in range(plant.nq)] != list(model.names)[1:]:
        raise ValueError("Pinocchio/MuJoCo coordinate order mismatch")
    np.testing.assert_allclose(plant.jnt_range.T, [model.lowerPositionLimit, model.upperPositionLimit],
                               rtol=0., atol=1e-12)
    rng = np.random.default_rng(601)
    mass = np.empty((8, 8))
    peaks = dict(tcp_m=0., rotation_rad=0., gravity_nm=0., inertia=0., bias=0., rnea=0.)
    poses = rng.uniform(model.lowerPositionLimit, model.upperPositionLimit, size=(samples, 8))
    poses[:, 7] = poses[:, 6] * (1 if tcp == "gripper_end" else -1)
    for q in (np.zeros(8), *poses):
        v, a = rng.normal(size=(2, 8))
        sim.qpos[:] = q
        sim.qvel[:] = 0.
        mj.mj_forward(plant, sim)
        pin.framesForwardKinematics(model, data, q)
        frame = data.oMf[model.getFrameId(tcp)]
        delta_xyz = frame.translation - sim.body(tcp).xpos
        delta_rot = pin.log3(frame.rotation.T @ sim.body(tcp).xmat.reshape(3, 3))
        gravity = pin.computeGeneralizedGravity(model, data, q) - sim.qfrc_bias
        mj.mj_fullM(plant, mass, sim.qM)
        delta_mass = pin.crba(model, data, q) - mass
        sim.qvel[:] = v
        mj.mj_forward(plant, sim)
        bias = pin.nonLinearEffects(model, data, q, v) - sim.qfrc_bias
        torque = pin.rnea(model, data, q, v, a) - (sim.qfrc_bias + mass @ a)
        for key, delta in zip(peaks, (delta_xyz, delta_rot, gravity, delta_mass, bias, torque)):
            peaks[key] = max(peaks[key], float(np.max(np.abs(delta))))
    return peaks
