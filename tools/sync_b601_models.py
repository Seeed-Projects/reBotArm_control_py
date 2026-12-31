"""Verify or refresh the official B601 URDFs, including every referenced mesh.

Read the pinned Seeed commit from local Git objects without switching branches.
The optional PolicyIK comparison accounts for its mesh prefix.
This tool never reads or modifies a calibration or an identification export.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1] / "urdf"
REVISION = "6c4181072bb7d371caf1bd7dc5b5a7aa642cb342"
URL = "https://github.com/Seeed-Projects/reBot-DevArm"


def _blob(checkout, path):
    """Read exactly this revision, even when the source checkout has local edits."""
    try:
        return subprocess.check_output(
            ["git", "--no-replace-objects", "-C", checkout, "cat-file", "blob", f"{REVISION}:{path}"],
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1"})
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"Missing {path} in {checkout} at {URL} revision {REVISION}") from exc


def assets(checkout, policy=None):
    yield PurePosixPath("SOURCE_LICENSE.txt"), "LICENSE"
    for variant in ("RS", "DM"):
        directory = PurePosixPath("Rebot_Arm_description") / variant
        relative = PurePosixPath("urdf") / f"ReBot_Arm_{variant}.urdf"
        urdf = directory / relative
        yield variant / relative, urdf
        xml = ET.fromstring(_blob(checkout, urdf))
        meshes = {m.attrib["filename"] for m in xml.iter("mesh")}
        print(f"{variant}: {len(meshes)} distinct URDF meshes")
        for mesh in sorted(meshes):
            dest = PurePosixPath(mesh.removeprefix("../"))
            if not mesh.startswith("../meshes/") or ".." in dest.parts:
                raise ValueError(mesh)
            yield variant / dest, directory / dest
        if policy:
            path = policy / "models" / variant.lower() / f"b601_{variant.lower()}.urdf"
            other = ET.parse(path)
            for mesh in other.iter("mesh"):
                name = mesh.attrib["filename"]
                if "../" + name not in meshes or (path.parent / name).read_bytes() != _blob(checkout, directory / name):
                    raise ValueError(f"PolicyIK mesh differs: {name}")
                mesh.set("filename", "../" + name)
            if ET.canonicalize(ET.tostring(xml), strip_text=True) != ET.canonicalize(
                    ET.tostring(other.getroot()), strip_text=True):
                raise ValueError(f"PolicyIK {variant} URDF differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help=f"Local reBot-DevArm repository containing {REVISION}")
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--check", action="store_true", help="read-only verification")
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    files = dict(assets(checkout, args.policy))
    manifest = dict(source=URL, revision=REVISION, license="CERN-OHL-W-2.0", sha256={})
    # Resolve the complete set before touching any local assets. An incomplete
    # clone must not leave an updated URDF pointing at missing meshes.
    for rel, source in files.items():
        manifest["sha256"][str(rel)] = sha256(_blob(checkout, source)).hexdigest()
    for rel, source in files.items():
        target = ROOT / rel
        if target.is_file() and sha256(target.read_bytes()).hexdigest() == manifest["sha256"][str(rel)]:
            continue
        if args.check:
            raise ValueError(f"Missing or changed asset: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_blob(checkout, source))
    index = ROOT / "source.json"
    content = (json.dumps(manifest, indent=2) + "\n").encode()
    if args.check:
        if index.read_bytes() != content:
            raise ValueError(f"Mismatch: {index}")
    else:
        index.write_bytes(content)
    print("Verified" if args.check else "Copied", len(files), "files from", REVISION)


if __name__ == "__main__":
    main()
