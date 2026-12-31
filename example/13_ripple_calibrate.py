"""PolicyIK 13 · 本仓库的双向齿槽力矩标定。默认仅离线检查。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example.b601_calibration import main as run


def main(argv=None):
    return run(13, argv)


if __name__ == "__main__":
    raise SystemExit(main())
