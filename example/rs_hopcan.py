"""RS inputs shared by the static and dynamic stages of Hopcan identification."""
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET


REVISION = "b7fda9b10dbfb496b41e1b132d32cc1034b23375"
STATIC_DIR = Path(__file__).resolve().parents[1] / "third_party/hopcan_static"
RS_CONFIG = "config/rebotRS.yaml"
RS_URDF = "reBot-B601-RS_fixend/urdf/ReBot_Arm_RS_sim.urdf"
SHARED_FILES = {
    RS_CONFIG: "107c76dc19ebe0425e0dccc56ace257e68328e44f973b55537cbb5a00ec5112a",
    RS_URDF: "aa8956b07cabd7755e4fd02c26baa0345ad073012c1c76068bc4893ae3a91563",
}


def verified_bytes(path, expected):
    raw = path.read_bytes() if path.is_file() else b""
    if sha256(raw).hexdigest() != expected:
        if STATIC_DIR in path.parents:
            raise ValueError(f"静态文件缺失或 SHA-256 校验失败 · {path}。"
                             f"请核对本仓库 third_party/hopcan_static 与 Hopcan {REVISION[:7]}。")
        raise ValueError(f"文件缺失或 SHA-256 校验失败 · {path}。请核对 hopcan/Parameter-Identification "
                         f"的 main 分支（{REVISION[:7]}）和 --hopcan-dir 路径，参见 README_zh.md 示例 13。")
    return raw


def fixed_template(directory):
    """Use Hopcan's six-axis CAD data without requiring its external mesh tree."""
    root = ET.fromstring(verified_bytes(directory / RS_URDF, SHARED_FILES[RS_URDF]))
    for material in root.findall("material"):
        root.remove(material)
    for link in root.findall("link"):
        for shape in link.findall("visual") + link.findall("collision"):
            link.remove(shape)
    return ET.tostring(root, encoding="unicode")
