"""Frame compatibility for the SDK's original RS calibration tools only.

The historical 112/121-pose regressor and v1 XML are tied to the pre-STEP
description. Never use these transforms to accept a new Hopcan export.
"""
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

# (pre-STEP xyz/rpy, STEP xyz/rpy). Only this complete revision is recognized.
_FRAMES = {
    "joint1": ("-0.00034283 -0.00098683 0.075", "0 0 0", "0 0 0.075", "0 0 0"),
    "joint2": ("0.020343 0.027237 0.07", "-1.5708 0 0", "0.02 0.02625 0.07", "-1.5707963267948966 0 0"),
    "joint4": ("0.228 -0.072746 0.0045", "0 0 0", "0.228 -0.0727461339178548 0.0045", "0 0 0"),
    "joint5": ("0.087 -0.048 -0.03075", "-1.5708 0 0", "0.087 -0.048 -0.03075", "-1.5707963267948966 0 0"),
    "joint6": ("0.0365 0 0.048", "0 1.5708 0", "0.0365 0 0.048", "0 1.5707963267948966 0"),
    "end_joint": ("0 0 0.16621", "3.1416 -1.5708 0", "0 0 0.16621", "3.141592653589793 -1.5707963267948966 0"),
}


def _values(text):
    return np.array(text.split(), dtype=float)


def step_calibration(root):
    """Re-express the old calibration before Pin merges the fixed tool inertia."""
    for name, (xyz, rpy, _, _) in _FRAMES.items():
        origin = root.find(f"joint[@name='{name}']/origin")
        if origin is None or not all(np.array_equal(_values(origin.get(k, "")), _values(s))
                                     for k, s in (("xyz", xyz), ("rpy", rpy))):
            return root  # Normal strict frame/axis checks will reject mixed revisions.
    for name, (_, _, xyz, rpy) in _FRAMES.items():
        root.find(f"joint[@name='{name}']/origin").attrib.update(xyz=xyz, rpy=rpy)
    com = root.find("link[@name='link1']/inertial/origin")
    if com is None:
        raise ValueError("Missing RS link1 inertial origin")
    shift = _values(_FRAMES["joint1"][0]) - _values(_FRAMES["joint1"][2])
    com.set("xyz", " ".join(map(str, (_values(com.get("xyz")) + shift).tolist())))
    return root


def calibrated_model(xml):
    return pin.buildModelFromXML(ET.tostring(step_calibration(ET.fromstring(xml)), encoding="unicode"))


def regression_model(model):
    """Keep historical gravity coefficients in their fitted joint frames."""
    if model.nq != 6 or not model.existFrame("gripper_end"):
        return model
    copy = model.copy()
    for name, (xyz, rpy, new_xyz, new_rpy) in _FRAMES.items():
        if name == "end_joint":
            continue
        placement = copy.jointPlacements[model.getJointId(name)]
        expected = pin.SE3(pin.rpy.rpyToMatrix(_values(new_rpy)), _values(new_xyz))
        if not placement.isApprox(expected, 1e-12):
            return model
        placement.translation = _values(xyz)
        placement.rotation = pin.rpy.rpyToMatrix(_values(rpy))
    return copy
