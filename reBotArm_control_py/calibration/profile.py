"""Opt-in, model-bound tuning files. No implicit profile or URDF discovery."""
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import isfinite
from pathlib import Path

import yaml

from .metrics import MOTORS


def _number(x, low, high, name):
    if type(x) not in (int, float) or not isfinite(x) or not low <= x <= high:
        raise ValueError(f"Invalid {name}: {x}")
    return float(x)


def _six(values, name):
    if not isinstance(values, (list, tuple)) or len(values) != 6:
        raise ValueError(f"Expected six entries in {name}")
    return tuple(values)


def _axis_values(value, name):
    """PolicyIK permits one shared scalar or six independent settings."""
    return (value,) * 6 if type(value) in (float, int) else _six(value, name)


def motor_models(group):
    # Direct motorbridge examples validate the same ordered JointCfg objects
    # before opening CAN, without constructing a second SDK connection.
    models = tuple(j.model for j in getattr(group, "_jcfgs", group))
    if len(models) != 6 or any(m not in MOTORS for m in models):
        raise ValueError(f"Unsupported B601 motor configuration {models}")
    return models


@dataclass(frozen=True)
class MITProfile:
    arm: str
    rate_hz: float
    urdf_sha256: str
    models: tuple
    kp: tuple
    kd: tuple
    friction_scale: tuple
    ripple_scale: tuple
    ripple_lead_s: tuple

    @classmethod
    def current(cls, ctrl):
        group, dyn = ctrl._arm_group, ctrl.dynamics
        return cls(dyn.variant, float(ctrl.rebotarm.rate), dyn.urdf_sha256,
                   motor_models(group), tuple(map(float, group._mit_kp)), tuple(map(float, group._mit_kd)),
                   (1.,)*6, (0.,)*6, (0.,)*6)

    @classmethod
    def from_policyik(cls, config, ctrl):
        """Convert only the six tuned axes. Never substitute a foreign hardware config."""
        group, dyn = ctrl._arm_group, ctrl.dynamics
        joints = _six(config["joints"], "joints")
        for joint, expected in zip(joints, group._jcfgs):
            if not isinstance(joint, dict) or any(
                joint.get(field) != getattr(expected, field)
                for field in ("name", "motor_id", "feedback_id", "model")
            ):
                raise ValueError(f"PolicyIK 轴序、电机型号或 ID 不符，{expected.name}")
        return cls(
            config["arm"], config["rate"], dyn.urdf_sha256, motor_models(group),
            tuple(j["kp"] for j in joints), tuple(j["kd"] for j in joints),
            _axis_values(config["friction_scale"], "friction_scale"),
            _axis_values(config["ripple_scale"], "ripple_scale"),
            _axis_values(config["ripple_lead_s"], "ripple_lead_s"),
        ).checked(dyn, group, ctrl.rebotarm.rate)

    def edit(self, axis, **changes):
        """Only replace the tested axis, preserving all other trials and axes."""
        fields = {}
        for name, value in changes.items():
            array = list(getattr(self, name))
            array[axis] = value
            fields[name] = tuple(array)
        return replace(self, **fields)

    def checked(self, dyn, group, rate):
        if not dyn.urdf_sha256 or self.urdf_sha256 != dyn.urdf_sha256:
            raise ValueError("MIT 参数与 --identified-urdf 的 SHA256 不匹配")
        if self.arm != dyn.variant or tuple(self.models) != motor_models(group):
            raise ValueError("MIT 参数的机型或电机型号不匹配")
        if _number(self.rate_hz, 1., 1.e5, "rate_hz") != rate:
            raise ValueError(f"MIT 参数需使用 {self.rate_hz:g} Hz")
        params = {}
        for name, low, high in (("kp", 0., [MOTORS[m].kp_max for m in self.models]),
                                ("kd", 0., [MOTORS[m].kd_max for m in self.models]),
                                ("friction_scale", 0., [1.]*6), ("ripple_lead_s", 0., [.005]*6)):
            values = _six(getattr(self, name), name)
            params[name] = tuple(_number(x, low, maximum, name) for x, maximum in zip(values, high))
        if min(params["kp"]) <= 0 or min(params["kd"]) <= 0:
            raise ValueError("MIT gains must be positive")
        scales = []
        for axis, scale in enumerate(_six(self.ripple_scale, "ripple_scale")):
            terms = dyn.ripple_terms[axis]
            if isinstance(scale, (tuple, list)):
                if not scale or len(scale) != sum(k > 0 for k, _, _ in terms):
                    raise ValueError(f"J{axis+1} 齿槽倍率个数与谐波不匹配")
                scales.append(tuple(_number(v, 0., 1., "ripple_scale") for v in scale))
            else:
                value = _number(scale, 0., 1., "ripple_scale")
                if value and not any(k or c for k, c, _ in terms):
                    raise ValueError(f"J{axis+1} 缺少齿槽参数")
                scales.append(value)
        return replace(self, **params, models=tuple(self.models), ripple_scale=tuple(scales))

    def encode(self):
        return yaml.safe_dump({"format": "b601-mit-v1", **asdict(self)},
                              sort_keys=False, allow_unicode=True).encode()

    @classmethod
    def _decode(cls, filename):
        with Path(filename).expanduser().open("rb") as f:
            raw = f.read(65537)
        if len(raw) > 65536:
            raise ValueError("MIT 参数文件过大")
        try:
            doc = yaml.safe_load(raw)
            if not isinstance(doc, dict) or doc.pop("format", None) != "b601-mit-v1":
                raise ValueError("需要案例 14 生成的 b601-mit-v1 YAML")
            return cls(**doc), sha256(raw).hexdigest()
        except (yaml.YAMLError, TypeError, OverflowError) as exc:
            raise ValueError(f"无法读取 MIT 参数文件 {filename}: {exc}") from exc

    @classmethod
    def read(cls, filename, dyn, group, rate):
        profile, digest = cls._decode(filename)
        try:
            return profile.checked(dyn, group, rate), digest
        except (TypeError, OverflowError) as exc:
            raise ValueError(f"无效的 MIT 参数 {filename}: {exc}") from exc
