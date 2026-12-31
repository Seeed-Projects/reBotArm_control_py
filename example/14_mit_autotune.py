"""PolicyIK 14 · 本仓库的摩擦校验和 MIT 自动调参。默认仅离线检查。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example.b601_calibration import main as run


def main(argv=None):
    return run(14, argv)


if __name__ == "__main__":
    raise SystemExit(main())
