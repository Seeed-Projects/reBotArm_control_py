"""Single-file, fixed-gripper B601-RS calibration for examples 11–15.

The standard URDF is usable by rigid-body tools. Its inertial tags alone
cannot represent an independent gravity fit, constant bias and rotor terms.
"""
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .._resources import ASSETS

from .hopcan_rs import bind_fused_rs_model, embedded_gravity
from .identified_rs import DEFAULT_RS_IDENTIFICATION, bind_identified_rs_model
from .static_rs import bind_rs_gravity, step_gravity
from .legacy_rs import calibrated_model

TAG = "rebot_identification"
JOINTS = " ".join(f"joint{i}" for i in range(1, 7))
STATIC = {"static_idx_g": 10, "static_pi_g": 10, "static_offset": 6}
DYNAMIC = {"base_cols": 36, "beta_inertial": 36, "pi_phys": 60, "fv": 6, "fc": 6}
TEMPLATE = DEFAULT_RS_IDENTIFICATION.with_name("rebot_rs.urdf")
LOCAL_RS_URDF = ASSETS / "calibration/rs/default.urdf"


def _checksum(root):
    # Protect the standard chain and its extension together, ignoring indentation.
    xml = ET.canonicalize(ET.tostring(root, encoding="unicode"), strip_text=True)
    return sha256(xml.encode()).hexdigest()


def _fields(fused):
    return {**STATIC, **DYNAMIC} if fused else {**STATIC, "armature": 6}


def _vector(name, text, size):
    values = (text or "").split()
    if len(values) != size:
        raise ValueError(f"RS 扩展 URDF 的 {name} 应有 {size} 个数值")
    dtype = np.int64 if name in ("static_idx_g", "base_cols") else np.float64
    result = np.asarray(values, dtype=dtype)
    if not np.isfinite(result).all() or (name in ("fv", "fc", "armature") and np.any(result < 0)):
        raise ValueError(f"RS 扩展 URDF 的 {name} 无效")
    return result


def encode_rs_urdf(standard, model, fit, *, fused, source_notice=None):
    """Append round-trip precision numeric XML, with no paths to the source data."""
    root = ET.parse(standard).getroot()
    root.set("name", "ReBot_Arm_RS_identified")
    # Match the joint limits enforced by the SDK, including J6.
    for i in range(6):
        limit = root.find(f"joint[@name='joint{i + 1}']/limit")
        limit.set("lower", str(float(model.lowerPositionLimit[i])))
        limit.set("upper", str(float(model.upperPositionLimit[i])))
    current = step_gravity(fit["static_idx_g" if fused else "idx_g"], fit)
    if not fused:
        fit = dict(static_idx_g=fit["idx_g"], static_pi_g=fit["pi_hat"][:len(fit["idx_g"])],
                   static_offset=fit["offset"], static_has_offset=fit["has_offset"], armature=model.armature)
    ext = ET.SubElement(root, TAG, version="1", model="rs", joints=JOINTS,
                        kind="fused" if fused else "static",
                        static_has_offset=str(bool(fit["static_has_offset"])).lower())
    if current:
        ext.set("static_frame", "step")
    for name, size in _fields(fused).items():
        text = " ".join(map(str, fit[name].tolist()))
        _vector(name, text, size)
        ET.SubElement(ext, name).text = text
    ext.set("sha256", _checksum(root))
    if source_notice is None:
        source_notice = ("RS model template from rebot-dynamics-id.\n"
                         + TEMPLATE.with_name("LICENSE").read_text(encoding="utf-8"))
    root.insert(0, ET.Comment("\n" + source_notice + "\n"))
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"


def load_rs_urdf(control_model, path):
    """Read one extended URDF. Use SDK kinematics, never a neighbouring NPZ or YAML."""
    path = Path(path).expanduser()
    if not path.is_file() or path.suffix.lower() != ".urdf":
        raise ValueError(f"找不到 RS 扩展 URDF：{path}")
    with path.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    return decode_rs_urdf(control_model, raw)[:4]


def decode_rs_urdf(control_model, raw):
    """Also expose the checked fields to the motion controller from the same bytes."""
    try:
        xml = raw.decode("utf-8")
        if len(raw) > 1024 * 1024 or "<!DOCTYPE" in xml or "<!ENTITY" in xml:
            raise ValueError("不支持过大的 URDF、DTD 或实体声明")
        root = ET.fromstring(xml)
        if root.tag != "robot" or len(root.findall(TAG)) != 1:
            raise ValueError("需要案例 13 导出的单文件扩展 URDF，普通 URDF 缺少独立重力参数和偏置")
        ext = root.find(TAG)
        if (ext.get("version") != "1" or ext.get("model") != "rs" or ext.get("joints") != JOINTS
                or ext.get("kind") not in ("static", "fused") or ext.get("static_has_offset") not in ("true", "false")):
            raise ValueError("RS 扩展 URDF 版本、机型、轴序或偏置标志不匹配")
        if ext.attrib.pop("sha256", None) != _checksum(root):
            raise ValueError("RS 扩展 URDF 校验失败，模型或参数已变化")
        fused = ext.get("kind") == "fused"
        fields = _fields(fused)
        if len(ext) != len(fields) or {child.tag for child in ext} != fields.keys():
            raise ValueError("RS 扩展 URDF 参数缺失或重复")
        fit = {key: _vector(key, ext.findtext(key), count) for key, count in fields.items()}
        fit["static_has_offset"] = np.array(ext.get("static_has_offset") == "true")
        if "static_frame" in ext.attrib:
            fit["static_frame"] = np.array(ext.get("static_frame"))
        source = calibrated_model(xml)
        model = bind_identified_rs_model(control_model, source, np.zeros(6) if fused else fit["armature"])
        if fused:
            fit.update(model=np.array("rs"), mode=np.array("real"), two_stage=np.array(True),
                       dynamic_only_regressor=np.array(True))
            model, gravity = bind_fused_rs_model(model, fit)
        else:
            gravity = bind_rs_gravity(model, embedded_gravity(fit))
        return model, gravity, ext.get("kind"), sha256(raw).hexdigest(), fit
    except (ET.ParseError, OverflowError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"无法读取 RS 扩展 URDF：{exc}") from exc
