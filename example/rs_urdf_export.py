"""Publish validated RS identification files without overwriting an earlier run."""

from hashlib import sha256
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pinocchio as pin

from example.rs_hopcan import REVISION, STATIC_DIR, fixed_template
from reBotArm_control_py.actuator import load_cfg
from reBotArm_control_py.dynamics.hopcan_rs import FUSED_NAME, bind_fused_rs_export
from reBotArm_control_py.dynamics.rs_urdf import LOCAL_RS_URDF, TEMPLATE, encode_rs_urdf, load_rs_urdf
from reBotArm_control_py.dynamics.static_rs import load_custom_rs_gravity, read_rs_fit, step_gravity
from reBotArm_control_py.kinematics import load_robot_model

URDF_NAME = "ReBot_Arm_RS_identified.urdf"


def urdf_path(output):
    if output.name == FUSED_NAME:
        return output.with_name(URDF_NAME)
    return output.with_suffix(".urdf")


def publish(model, source, output, env, *, hopcan=None, expected_digest=None):
    """Keep NPZ compatibility and publish a portable, independently checked URDF."""
    fit, digest = read_rs_fit(source)
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("辨识文件在校验后发生变化")
    target = urdf_path(output)
    with TemporaryDirectory(prefix="rs-urdf-") as temp:
        folder = Path(temp)
        standard = TEMPLATE
        if hopcan is not None:
            reference, gravity, current = bind_fused_rs_export(model, fit)
            # Hopcan anchors unobservable parameters to the input CAD inertia.
            # Matching joint frames alone would still reuse an old calibration.
            template = TEMPLATE
            if current:
                template = folder / "fixed.urdf"
                template.write_text(fixed_template(hopcan), encoding="utf-8")
            # The upstream script enables pickle. Pass a fresh numeric archive
            # containing only the fields it consumes, never a user archive.
            fields = ("two_stage", "base_cols", "beta_inertial", "static_idx_g", "static_pi_g", "fv", "fc")
            np.savez(folder / "input.npz", **{k: fit[k] for k in fields})
            standard = folder / "standard.urdf"
            subprocess.run([sys.executable, "src/export_identified_urdf.py", "--model", "rs",
                            "--urdf", str(template), "--params", str(folder / "input.npz"),
                            "--out", str(standard)], check=True, cwd=hopcan, env=env)
        else:
            reference = model
            gravity, verified = load_custom_rs_gravity(model, source)
            current = step_gravity(fit["idx_g"], fit)
            if current:
                standard = folder / "fixed.urdf"
                standard.write_text(fixed_template(STATIC_DIR), encoding="utf-8")
                reference = pin.buildModelFromUrdf(str(standard))
            if verified != digest:
                raise ValueError("静态参数在校验后发生变化")
        notice = None
        if current:
            notice = (f"RS fixed-gripper template from hopcan/Parameter-Identification @ {REVISION}.\n"
                      "Based on Seeed-Projects/reBot-DevArm, RS, CERN-OHL-W-2.0.\n"
                      + (STATIC_DIR / "LICENSE").read_text(encoding="utf-8"))
        xml = encode_rs_urdf(standard, reference, fit, fused=hopcan is not None, source_notice=notice)
        check = folder / "roundtrip.urdf"
        check.write_bytes(xml)
        native = load_robot_model(load_cfg("rebotarm_rs.yaml")["urdf_path"])
        restored, restored_g, kind, checksum = load_rs_urdf(native, check)
        data, other = reference.createData(), restored.createData()
        for q in (np.zeros(6), np.radians([1.8, 25., 82., -29.5, 5., -1.45])):
            if (not np.array_equal(gravity(q), restored_g(q))
                    or not np.allclose(pin.crba(reference, data, q), pin.crba(restored, other, q),
                                       atol=1e-12, rtol=1e-12)):
                raise ValueError("扩展 URDF 回读校验失败，重力或惯量不一致")
        if output != target:
            raw = source.read_bytes()
            if sha256(raw).hexdigest() != digest:
                raise ValueError("辨识文件在导出时发生变化")
            with output.open("xb") as stream:
                stream.write(raw)
            print(f"保留 NPZ · {output}")
        with target.open("xb") as stream:
            stream.write(xml)
    print(f"已导出 RS 单文件扩展 URDF · {target} · urdf-{kind}-{checksum[:12]}")
    print("以下为离线检查命令，去掉 --dry-run 才会连接实机。")
    for script in ("11_rs_hand_guided_damping.py", "12_rs_cartesian_impedance.py"):
        print(shlex.join([sys.executable, str(Path(__file__).with_name(script)), "--urdf", str(target), "--dry-run"]))
    if target == LOCAL_RS_URDF:
        print("已设为案例 11、12 的本机默认模型。")
    else:
        print("确认适用于本机后，可复制以下命令设为案例 11、12 的默认模型（会替换本机默认文件）")
        print(shlex.join(["install", "-Dm644", "--", str(target), str(LOCAL_RS_URDF)]))
    print("案例 14 绕圈和 15 画矩形默认读取 calibration/rs/interactive.yaml 选定的辨识和调参文件。")
    print("若要单独试用本次导出的模型和硬件增益，按 docs/b601_shapes_zh.md 核对后加以下参数。")
    print(shlex.join(["--arm", "rs", "--identified-urdf", str(target)]))
