"""B601 fixed-gripper feedforward. No motor I/O, no calibration auto-discovery."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

from .static_rs import read_rs_fit

JOINTS = [f"joint{i}" for i in range(1, 7)]
_ZERO = np.zeros(6)


@dataclass(frozen=True)
class Compensation:
    """Optional MIT feedforward settings. Velocities are in rad/s, torque in N m."""
    inverse_dynamics: bool = True
    friction_scale: float | tuple[float, ...] = 1.
    friction_speed: float | tuple[float, ...] | None = None
    ripple_scale: float = 0.
    torque_limit: float | tuple[float, ...] | None = None
    hold_integral_rate: float = 3.
    tracking_integral_rate: float = 1.
    payload_kg: float = 0.
    hold_velocity_lead_s: float | None = None

    def __post_init__(self):
        if not np.isfinite(self.payload_kg) or self.payload_kg < 0:
            raise ValueError("payload_kg must be nonnegative")
        if type(self.inverse_dynamics) is not bool:
            raise ValueError("inverse_dynamics must be boolean")
        for name in ("hold_integral_rate", "tracking_integral_rate", "ripple_scale"):
            value = getattr(self, name)
            if np.shape(value) != () or not np.isfinite(value) or value < 0.:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.hold_velocity_lead_s is not None and (
                not np.isfinite(self.hold_velocity_lead_s) or self.hold_velocity_lead_s < 0.):
            raise ValueError("hold_velocity_lead_s must be finite and nonnegative")
        for name in ("friction_scale", "friction_speed", "torque_limit"):
            value = getattr(self, name)
            if value is None and name != "friction_scale":
                continue
            a = np.asarray(value, dtype=float)
            if a.shape not in ((), (6,)) or not np.isfinite(a).all():
                raise ValueError(f"{name} must be a finite scalar or six finite values")
            if name == "friction_scale":
                if (a < 0.).any():
                    raise ValueError("friction_scale must be nonnegative")
            elif (a <= 0.).any():
                raise ValueError(f"{name} must be positive")
            # A mutable input must not bypass validation during motion.
            object.__setattr__(self, name, tuple(a.tolist()) if a.ndim else float(a))


def _physical(inertia, name):
    if (not np.isfinite(inertia.toDynamicParameters()).all() or not 0 < inertia.mass <= 10
            or np.linalg.norm(inertia.lever) > .60):
        raise ValueError(f"{name}: invalid B601 mass or centre of mass")
    moments = np.linalg.eigvalsh(inertia.inertia)
    if (not np.isfinite(moments).all() or moments[0] <= 0 or moments[-1] > .60**2 * inertia.mass
            or moments[-1] > moments[0] + moments[1] + 1e-12):
        raise ValueError(f"{name}: nonphysical inertia tensor")


def _vector(text, n, name):
    v = np.array((text or "").split(), dtype=float)
    if v.shape != (n,) or not np.isfinite(v).all():
        raise ValueError(f"{name}: expected {n} finite numbers")
    return v


def _number(node, field):
    if node is None or field not in node.attrib:
        raise ValueError(f"Missing {field}")
    return _vector(node.get(field), 1, field)[0]


def _origin(node):
    if len(node.findall("origin")) != 1:
        raise ValueError("Missing or duplicate origin")
    origin = node.find("origin")
    for field in ("xyz", "rpy"):
        _vector(origin.get(field, "0 0 0"), 3, field)


def _ripple(joint):
    nodes = joint.findall("torque_ripple")
    if not nodes:
        return []
    if len(nodes) != 1:
        raise ValueError("Invalid torque_ripple")
    node = nodes[0]
    result = [(0., _vector(node.get("offset_nm", "0"), 1, "offset_nm")[0], 0.)]
    for term in node:
        order, cos, sin = (_number(term, k) for k in ("order", "cos_nm", "sin_nm"))
        if term.tag != "harmonic" or order <= 0:
            raise ValueError("Invalid cogging harmonic")
        result.append((order, cos, sin))
    return result


def _joint_ripple(joint, effort):
    terms = _ripple(joint)
    if sum(np.hypot(c, s) for _, c, s in terms) > effort:
        raise ValueError(f"{joint.get('name')}: excessive ripple")
    return terms


def _read_export(path, nominal, variant, tcp, control_model):
    """Validate a Hopcan export or an explicitly supplied RS example 13 file."""
    path = Path(path).expanduser()
    with path.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    xml = raw.decode("utf-8-sig")
    if len(raw) > 1024 * 1024 or "<!DOCTYPE" in xml or "<!ENTITY" in xml:
        raise ValueError("Expected a small URDF without DTDs or entities")
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid identified URDF: {exc}") from exc
    if (variant == "rs" and root.tag == "robot" and root.get("name") == "ReBot_Arm_RS_identified"):
        # Example 13 keeps the independent gravity coefficients and offset
        # under rebot_identification. The standard inertia tags alone would
        # silently discard the static calibration. Never load a sibling file.
        from .rs_urdf import decode_rs_urdf
        model, gravity, kind, digest, fit = decode_rs_urdf(control_model, raw)
        ripple = []
        for i, name in enumerate(JOINTS, 1):
            _physical(model.inertias[i], name)
            joint = root.find(f"joint[@name='{name}']")
            ripple.append(_joint_ripple(joint, nominal.effortLimit[i - 1]))
        return (model, fit.get("fv", np.zeros(6)), fit.get("fc", np.zeros(6)),
                ripple, digest, gravity, "rs-" + kind)
    expected = {"rs": "ReBot_Arm_RS_sim", "dm": "reBot-DevArm_fixend"}[variant]
    if root.tag != "robot" or root.get("name") != expected:
        raise ValueError(f"Expected a Hopcan {variant.upper()} export ({expected})")
    links = ["base_link", *[f"link{i}" for i in range(1, 7)], "end_link"]
    if sorted(l.get("name", "") for l in root.findall("link")) != sorted(links):
        raise ValueError("Expected six links and one fixed end_link")
    for link in root.findall("link"):
        name = link.get("name")
        # Imported files need no meshes. Only the SDK's own geometry is used.
        for geom in (*link.findall("visual"), *link.findall("collision")):
            link.remove(geom)
        if name == "end_link":
            if link.find("inertial") is not None:
                raise ValueError("Hopcan folds the fixed gripper into link6. Duplicate end_link inertia")
            continue
        if len(link.findall("inertial")) != 1:
            raise ValueError(f"{name}: missing or duplicate inertial")
        body = link.find("inertial")
        if any(len(body.findall(tag)) != 1 for tag in ("mass", "inertia")):
            raise ValueError(f"{name}: missing or duplicate mass/inertia")
        _origin(body)
        mass = _number(body.find("mass"), "value")
        _vector(body.find("origin").get("xyz"), 3, name)
        if mass <= 0 or mass > 10:
            raise ValueError(f"{name}: invalid mass")
        for field in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
            _number(body.find("inertia"), field)
    joints = root.findall("joint")
    if [j.get("name") for j in joints] != JOINTS + ["end_joint"]:
        raise ValueError("Expected joint1 … joint6 in order and fixed end_joint")
    fv, fc, ripple = np.zeros(6), np.zeros(6), []
    for i, joint in enumerate(joints):
        name = joint.get("name")
        if (joint.get("type") != ("revolute" if i < 6 else "fixed")
                or joint.find("mimic") is not None
                or len(joint.findall("parent")) != 1 or joint.find("parent").get("link") != links[i]
                or len(joint.findall("child")) != 1 or joint.find("child").get("link") != links[i + 1]):
            raise ValueError(f"{name}: invalid six-axis topology or fixed TCP")
        _origin(joint)
        if i == 6:
            continue
        axis = joint.find("axis")
        if (len(joint.findall("axis")) != 1 or len(joint.findall("limit")) != 1
                or not np.isclose(np.linalg.norm(_vector(axis.get("xyz"), 3, name)), 1., atol=1e-9, rtol=0)):
            raise ValueError(f"{name}: invalid joint axis")
        limit = joint.find("limit")
        for field, ref in (("lower", nominal.lowerPositionLimit), ("upper", nominal.upperPositionLimit),
                           ("effort", nominal.effortLimit), ("velocity", nominal.velocityLimit)):
            if abs(_number(limit, field) - ref[i]) > 1e-9:
                raise ValueError(f"{name}: {field} limit differs from the official model")
        if len(joint.findall("dynamics")) > 1:
            raise ValueError(f"{name}: duplicate dynamics tags")
        dyn = joint.find("dynamics")
        if dyn is not None:
            fv[i], fc[i] = _number(dyn, "damping"), _number(dyn, "friction")
        ripple.append(_joint_ripple(joint, nominal.effortLimit[i]))
    try:
        source = pin.buildModelFromXML(ET.tostring(root, encoding="unicode"))
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"Invalid Hopcan model: {exc}") from exc
    if (source.nq, source.nv, list(source.names)[1:]) != (6, 6, JOINTS):
        raise ValueError("Expected six scalar joints")
    out = nominal.copy()
    _physical(source.inertias[0], "base_link")
    for i, name in enumerate(JOINTS, 1):
        if (source.parents[i] != nominal.parents[i]
                or not source.jointPlacements[i].isApprox(nominal.jointPlacements[i], 1e-9)
                or not np.allclose(source.joints[i].createData().S, nominal.joints[i].createData().S,
                                   atol=1e-10, rtol=0)):
            raise ValueError(f"{name}: mounting or signed axis mismatch")
        _physical(source.inertias[i], name)
        out.inertias[i] = source.inertias[i]
    endpoint = source.frames[source.getFrameId("end_link")]
    tool = nominal.frames[nominal.getFrameId(tcp)]
    if endpoint.parentJoint != 6 or tool.parentJoint != 6 or not endpoint.placement.isApprox(tool.placement, 1e-9):
        raise ValueError("Fixed TCP mismatch")
    return out, fv, fc, ripple, sha256(raw).hexdigest(), None, "hopcan"


def _field(values, key, size, kinds="f"):
    v = values.get(key)
    if v is None or v.shape != (size,) or v.dtype.kind not in kinds or not np.isfinite(v).all():
        raise ValueError(f"Missing or invalid Hopcan field: {key}")
    return v


def _flag(values, key):
    v = values.get(key)
    if v is None or v.shape != () or v.dtype.kind != "b":
        raise ValueError(f"Expected boolean Hopcan flag: {key}")
    return bool(v)


def _label(values, key):
    value = values.get(key)
    if value is None or value.shape != () or value.dtype.kind != "U":
        raise ValueError(f"Expected a string Hopcan label: {key}")
    return value.item()


def _static_terms(values, nominal):
    # Standalone static files have no model label. Verify their unfitted
    # [m, mx, my, mz] columns against the current, closed-gripper model.
    dynamic = "two_stage" in values
    prefix = "static_" if dynamic else ""
    idx = _field(values, prefix + "idx_g", 10, "iu")
    if np.unique(idx).size != 10 or (idx < 0).any() or (idx >= 24).any():
        raise ValueError("Invalid Hopcan gravity columns")
    offset = _field(values, prefix + "offset", 6)
    has_offset = _flag(values, prefix + "has_offset")
    if not has_offset and offset.any():
        raise ValueError("Inconsistent Hopcan bias")
    if dynamic:
        weights = _field(values, "static_pi_g", 10)
    else:
        if (_label(values, "param_mode") != "base" or _label(values, "data_source") != "hardware_static"
                or not np.array_equal(values.get("joint_names"), JOINTS)
                or "idx_f" not in values or values["idx_f"].shape != (0,)
                or np.any(_field(values, "f_c_static", 6) < 0)):
            raise ValueError("Expected a six-axis static Hopcan gravity fit without friction columns")
        # f_c_static is a paired hold diagnostic, not a sliding friction coefficient.
        n = 16 if has_offset else 10
        fit = _field(values, "pi_hat", n)
        nominal_fit = _field(values, "pi_true_b", n)
        reference = np.concatenate([a.toDynamicParameters()[:4] for a in nominal.inertias[1:]])
        if not np.allclose(reference[idx], nominal_fit[:10], atol=1e-10, rtol=1e-7):
            raise ValueError("Static identification model mismatch")
        if has_offset and not np.array_equal(fit[10:], offset):
            raise ValueError("Inconsistent static offset")
        weights = fit[:10]
    columns = (idx // 4 * 10 + idx % 4).astype(int)
    # The QR pivot order can vary between fits. Verify the actual basis
    # instead of assuming that RS and DM share a hard-coded index list.
    data = nominal.createData()
    rng = np.random.default_rng(601)
    matrix = np.vstack([
        pin.computeJointTorqueRegressor(nominal, data, q, _ZERO, _ZERO)[:, columns]
        for q in rng.uniform(nominal.lowerPositionLimit, nominal.upperPositionLimit, (16, 6))
    ])
    if np.linalg.matrix_rank(matrix) != len(columns) or np.any(np.abs(offset) > nominal.effortLimit):
        raise ValueError("Incompatible gravity regressor or bias")
    return columns, weights, offset


def _two_stage(values, model, nominal, variant, static):
    if (_label(values, "model") != variant or _label(values, "mode") not in ("real", "sim")
            or not _flag(values, "two_stage") or not _flag(values, "dynamic_only_regressor")):
        raise ValueError(f"Expected a two-stage {variant.upper()} Hopcan NPZ")
    pi = _field(values, "pi_phys", 60)
    beta = _field(values, "beta_inertial", 36)
    columns = _field(values, "base_cols", 36, "iu")
    dependent = _field(values, "dep_cols", 24, "iu")
    if not np.array_equal(np.sort(np.r_[columns, dependent]), np.arange(60)):
        raise ValueError("Invalid dynamic regressor columns")
    kd = values.get("Kd")
    if kd is None or kd.shape != (36, 24) or kd.dtype.kind != "f":
        raise ValueError("Missing dynamic regressor transformation")
    cad = np.concatenate([b.toDynamicParameters() for b in nominal.inertias[1:]])
    if not np.allclose(cad[columns] + kd @ cad[dependent], _field(values, "beta_cad", 36),
                       atol=1e-9, rtol=1e-7):
        raise ValueError("NPZ calibration for a different CAD model")
    # Independent cross-check of the physical realization against the
    # exported basis. Evaluate in the current frames, never in legacy frames.
    data = model.createData()
    rng = np.random.default_rng(601)
    samples = []
    for q in rng.uniform(model.lowerPositionLimit, model.upperPositionLimit, (16, 6)):
        y = pin.computeJointTorqueRegressor(model, data, q, *rng.normal(size=(2, 6))).copy()
        yg = pin.computeJointTorqueRegressor(model, data, q, _ZERO, _ZERO).copy()
        y -= yg
        samples.append(y[:, columns])
        if (not np.allclose(y @ pi, y[:, columns] @ beta, atol=1e-9, rtol=1e-7)
                or not np.allclose(y[:, dependent], y[:, columns] @ kd, atol=1e-9, rtol=1e-7)):
            raise ValueError("NPZ inertia and base regressor mismatch")
        # The export projects onto physical inertias. Its gravity is only
        # approximate and excludes the independent offset saved in the NPZ.
        dg = yg[:, static[0]] @ static[1] - pin.computeGeneralizedGravity(model, data, q)
        if np.any(np.abs(dg) > .01 * nominal.effortLimit):
            raise ValueError("URDF and NPZ gravity do not match")
    if np.linalg.matrix_rank(np.vstack(samples)) != len(columns):
        raise ValueError("Singular dynamic regressor basis")
    for i, block in enumerate(pi.reshape(6, 10), 1):
        if block[0] <= 0:
            raise ValueError(f"joint{i}: invalid fitted mass")
        body = pin.Inertia.FromDynamicParameters(block)
        _physical(body, f"joint{i}")
        model.inertias[i] = body
    fv, fc = _field(values, "fv", 6), _field(values, "fc", 6)
    if not _flag(values, "include_friction") and (fv.any() or fc.any()):
        raise ValueError("Inconsistent friction flag")
    v0 = values.get("coulomb_v0")
    if v0 is None or v0.shape != () or v0.dtype.kind != "f" or v0 <= 0.:
        raise ValueError("Invalid Coulomb transition speed")
    bias = _field(values, "bias", 6)
    if (not _flag(values, "include_bias") and bias.any()) or (np.abs(bias) > nominal.effortLimit).any():
        raise ValueError("Inconsistent dynamic bias flag")
    parts = [beta]
    if _flag(values, "include_friction"):
        parts.extend([fv, fc])
    if _flag(values, "include_bias"):
        parts.append(bias)
    theta = np.concatenate(parts)
    if not np.array_equal(_field(values, "theta_hat", len(theta)), theta):
        raise ValueError("Inconsistent two-stage parameter vector")
    return fv, fc, float(v0), bias


class MotionDynamics:
    """Dedicated per-controller six-axis model with one source per torque term.

    A plain URDF uses the fitted physical inertias. A matching two-stage
    archive replaces those inertias with pi_phys and supplies independent
    gravity, offsets and friction. A static archive changes only gravity.
    An RS example 13 URDF is self-contained, including its gravity basis.
    """
    def __init__(self, control_model, identified_urdf=None, identified_npz=None, *,
                 compensation=Compensation()):
        names = list(control_model.names)[1:]
        if (control_model.nq != 8 or control_model.nv != 8 or names[:6] != JOINTS
                or names[6:] not in (["gripper_joint1", "gripper_joint2"], ["finger_left", "finger_right"])):
            raise ValueError("Expected B601 arm followed by two finger slides")
        self.variant = "rs" if names[6] == "gripper_joint1" else "dm"
        tcp = "gripper_end" if self.variant == "rs" else "end_link"
        if not control_model.existFrame(tcp):
            raise ValueError(f"Missing B601 TCP {tcp}")
        nominal = pin.buildReducedModel(control_model, [7, 8], pin.neutral(control_model))
        self.settings = compensation
        self.urdf_sha256 = self.npz_sha256 = None
        self.urdf_kind = None
        self._rs_gravity = None
        self.model = nominal.copy()
        self.fv, self.fc, self._ripple = np.zeros(6), np.zeros(6), []
        self._static = None
        speed = .05
        if identified_urdf is not None:
            (self.model, self.fv, self.fc, self._ripple, self.urdf_sha256,
             self._rs_gravity, self.urdf_kind) = _read_export(identified_urdf, nominal, self.variant, tcp, control_model)
        if identified_npz is not None:
            if self._rs_gravity is not None:
                raise ValueError("案例 13 的扩展 URDF 已含独立重力和偏置，请单独使用，不要叠加 NPZ")
            values, self.npz_sha256 = read_rs_fit(identified_npz)
            if any(v.dtype.kind not in "iufbUS" or (v.dtype.kind == "f" and not np.isfinite(v).all())
                   for v in values.values()):
                raise ValueError("NPZ contains invalid types or non-finite values")
            columns, weights, offset = _static_terms(values, nominal)
            if "two_stage" in values:
                if identified_urdf is None:
                    raise ValueError("Pair the dynamic NPZ with its identified_urdf for frame validation")
                fv, fc, speed, bias = _two_stage(values, self.model, nominal, self.variant, (columns, weights))
                if not np.allclose([self.fv, self.fc], [fv, fc], atol=5.1e-7, rtol=0):
                    raise ValueError("URDF and NPZ friction do not match")
                self.fv, self.fc = fv, fc
                offset = offset + bias
            self._static = columns, weights, offset
        if (np.any(self.fv < 0) or np.any(self.fc < 0) or np.any(self.fc > nominal.effortLimit)
                or np.any(self.fv > nominal.effortLimit)):
            raise ValueError("Invalid viscous or Coulomb friction")
        if compensation.ripple_scale and not any(self._ripple):
            raise ValueError("ripple_scale requires per-joint torque_ripple data")
        self.friction_speed = compensation.friction_speed if compensation.friction_speed is not None else speed
        self._friction_scale = np.asarray(compensation.friction_scale)
        self._friction_speed = np.asarray(self.friction_speed)
        self.limits = nominal.effortLimit.copy()
        if compensation.torque_limit is not None:
            self.limits = np.minimum(self.limits, compensation.torque_limit)
        # RNEA uses only inertia and velocity terms. The gravity model uses
        # the measured posture separately, including any independent bias.
        self._payload = None
        if compensation.payload_kg:
            # Known point load at the official TCP. Link 6 already contains
            # the gripper. Never add the load to the geometry or to both fits.
            point = self.model.frames[self.model.getFrameId(tcp)].placement.translation
            extra = pin.Inertia(compensation.payload_kg, point, np.zeros((3, 3)))
            self.model.inertias[6] = self.model.inertias[6] + extra
            self._payload = extra.toDynamicParameters()
        self._inertial = self.model.copy()
        self._inertial.gravity = pin.Motion.Zero()
        self._data = self.model.createData()
        self._dynamic_data = self._inertial.createData()
        if identified_urdf is not None or identified_npz is not None or compensation.payload_kg:
            rng = np.random.default_rng(601)
            for q in (_ZERO, *rng.uniform(nominal.lowerPositionLimit, nominal.upperPositionLimit, (32, 6))):
                mass = pin.crba(self.model, self._data, q)
                gravity = self.gravity(q)
                if (np.linalg.eigvalsh(mass)[0] <= 0 or not np.isfinite(gravity).all()
                        or (np.abs(gravity) > nominal.effortLimit).any()):
                    raise ValueError("Identification exceeds the B601 gravity or inertia envelope")

    def base_inertia(self, position):
        """J1 inertia in kg m² at the requested pose with all other axes locked."""
        q = np.asarray(position, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("Expected six finite inertia coordinates")
        inertia = float(pin.crba(self.model, self._data, q)[0, 0])
        if not np.isfinite(inertia) or inertia <= 0.:
            raise ValueError("Invalid base inertia")
        return inertia

    def gravity(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("Expected six finite gravity coordinates")
        return self._gravity(q)

    def _gravity(self, q):
        if self._rs_gravity is not None:
            gravity = self._rs_gravity(q)
            if self._payload is not None:
                y = pin.computeJointTorqueRegressor(self.model, self._data, q, _ZERO, _ZERO)
                gravity += y[:, 50:60] @ self._payload
            return gravity
        if self._static is None:
            return pin.computeGeneralizedGravity(self.model, self._data, q).copy()
        columns, weights, offset = self._static
        y = pin.computeJointTorqueRegressor(self.model, self._data, q, _ZERO, _ZERO)
        gravity = y[:, columns] @ weights + offset
        if self._payload is not None:
            gravity += y[:, 50:60] @ self._payload
        return gravity

    def friction(self, velocity):
        velocity = np.asarray(velocity, dtype=float)
        if velocity.shape != (6,) or not np.isfinite(velocity).all():
            raise ValueError("Expected six finite friction velocities")
        return self._friction(velocity)

    def _friction(self, velocity):
        return self._friction_scale * (
            self.fv * velocity + self.fc * np.tanh(velocity / self._friction_speed))

    @property
    def ripple_terms(self):
        """Six immutable lists of (order, cos, sin). Order zero is a constant offset."""
        return tuple(tuple(axis) for axis in self._ripple) or ((),) * 6

    def torque(self, measured, position, velocity, acceleration, *, gravity=True, motor_torque=None):
        """Optional tuned motor torque replaces, rather than adds to, stock friction and ripple."""
        states = np.asarray([measured, position, velocity, acceleration], dtype=float)
        if states.shape != (4, 6) or not np.isfinite(states).all():
            raise ValueError("Expected finite six-axis feedback and references")
        measured, position, velocity, acceleration = states
        tau = self._gravity(measured) if gravity else np.zeros(6)
        if self.settings.inverse_dynamics:
            tau += pin.rnea(self._inertial, self._dynamic_data, position, velocity, acceleration)
        if motor_torque is None:
            tau += self._friction(velocity)
        else:
            if np.shape(motor_torque) != (6,) or not np.isfinite(motor_torque).all():
                raise ValueError("Invalid tuned motor torque")
            tau += motor_torque
        if motor_torque is None and self.settings.ripple_scale:
            for i, terms in enumerate(self._ripple):
                for order, cosine, sine in terms:
                    phase = order * measured[i]
                    tau[i] += self.settings.ripple_scale * (cosine * np.cos(phase) + sine * np.sin(phase))
        if not np.isfinite(tau).all():
            raise ValueError("Invalid feedforward torque")
        return np.clip(tau, -self.limits, self.limits)
