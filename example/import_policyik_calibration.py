"""Import an existing PolicyIK 13 + 14 pair. This command has no hardware mode."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reBotArm_control_py.actuator import RebotArm
from reBotArm_control_py.calibration.profile import MITProfile
from reBotArm_control_py.controllers import RebotArmEndPose
from reBotArm_control_py.dynamics.rs_urdf import TAG


def _base_model(path, digest):
    """Compare *all* fields except the added ripple elements and derived checksum."""
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"校验时文件已变化 {path}")
    # Both inputs already passed the SDK URDF parser, including size and DTD checks.
    root = ET.fromstring(raw)
    for joint in root.findall("joint"):
        for tag in joint.findall("torque_ripple"):
            joint.remove(tag)
    for element in root.findall(TAG):
        element.attrib.pop("sha256", None)
    return ET.canonicalize(ET.tostring(root, encoding="unicode"), strip_text=True), raw


def _create(path, data):
    """Never replace an existing result. Identical imports are idempotent."""
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"已有不同的文件，请另选 --output-prefix，{path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def convert(source_config, identified, output_prefix=None, apply=False):
    config_file, identified = (Path(p).expanduser() for p in (source_config, identified))
    raw = config_file.read_bytes()
    if len(raw) > 65536:
        raise ValueError("配置文件过大")
    cfg = yaml.safe_load(raw)
    if not isinstance(cfg, dict) or cfg.get("arm") not in ("rs", "dm"):
        raise ValueError("请提供 PolicyIK 的 B601 配置 YAML")
    directory = config_file.parent / cfg["calibration_dir"]
    models = list(directory.glob("*.urdf"))
    if len(models) != 1:
        raise ValueError(f"需要 calibration_dir 下唯一的 *.urdf 文件，实际找到 {len(models)} 个")
    source = models[0]
    rs = cfg["arm"] == "rs"
    if cfg["end_effector_frame"] != ("gripper_end" if rs else "end_link"):
        raise ValueError("末端坐标系不一致")
    arm = RebotArm(f"rebotarm_{cfg['arm']}.yaml", rate=250 if rs else 200)
    base = RebotArmEndPose(arm, identified_urdf=identified, arm_control_mode="mit")
    tuned = RebotArmEndPose(arm, identified_urdf=source, arm_control_mode="mit")
    model, data = _base_model(source, tuned.dynamics.urdf_sha256)
    if model != _base_model(identified, base.dynamics.urdf_sha256)[0]:
        raise ValueError("PolicyIK 模型和指定的原始辨识文件不一致，不会合并不同批次的参数")
    profile = MITProfile.from_policyik(cfg, tuned)
    prefix = Path(output_prefix).expanduser() if output_prefix else identified.with_suffix(".policyik")
    urdf, output = Path(f"{prefix}.urdf"), Path(f"{prefix}.mit.yaml")
    if urdf.resolve() in (source.resolve(), identified.resolve()) or output.resolve() == config_file.resolve():
        raise ValueError("输出不能与输入同名")
    print(f"原始辨识 {identified}  {base.dynamics.urdf_sha256[:12]}\n"
          f"齿槽模型 {source}  {profile.urdf_sha256[:12]}\n"
          f"调参来源 {config_file}  {sha256(raw).hexdigest()[:12]}")
    for j, terms in enumerate(tuned.dynamics.ripple_terms):
        orders = [int(k) for k, _, _ in terms if k > 0]
        print(f"J{j+1}  Kp/Kd {profile.kp[j]:g}/{profile.kd[j]:g}  摩擦 {profile.friction_scale[j]:g}"
              f"  阶次 {orders}  倍率 {profile.ripple_scale[j]}  提前 {profile.ripple_lead_s[j]*1000:g} ms")
    if apply:
        files = [(urdf, data), (output, profile.encode())]
        for path, content in files:
            if path.exists() and path.read_bytes() != content:
                raise ValueError(f"已有不同的文件，请另选 --output-prefix，{path}")
        for path, content in files:
            _create(path, content)
        loaded = RebotArmEndPose(arm, identified_urdf=urdf, arm_control_mode="mit", mit_profile=output)
        if loaded._drive.profile != profile:
            raise ValueError("导入后的配置与原参数不符")
        print("已在本仓库保存并回读两份参数。")
    else:
        print("仅核对，未写入。加 --apply 可另存一套独立参数。")
    print(f"--identified-urdf {urdf} --mit-profile {output}")
    return urdf, output


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--source-config", required=True, type=Path, help="PolicyIK 14 已写入的 YAML")
    p.add_argument("--identified-urdf", required=True, type=Path, help="本仓库中同一台设备的原始辨识 URDF")
    p.add_argument("--output-prefix", type=Path, help="输出前缀，默认在原始辨识名后附加 .policyik")
    p.add_argument("--apply", action="store_true", help="核对通过后另存，不覆盖已有参数")
    args = p.parse_args(argv)
    try:
        convert(args.source_config, args.identified_urdf, args.output_prefix, args.apply)
    except (ValueError, TypeError, KeyError, RuntimeError, OSError, yaml.YAMLError) as exc:
        print(f"未完成导入，{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
