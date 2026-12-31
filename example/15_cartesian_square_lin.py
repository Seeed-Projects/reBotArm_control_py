#!/usr/bin/env python3
"""B601 正面与水平面直线画矩形，对应 PolicyIK 15。

默认只检查路径。--sim 使用 MuJoCo，--real 才连接并使能真实设备。
RS MIT 默认与案例 7、8 共用 calibration/rs/interactive.yaml 的辨识和调参文件。
    python example/15_cartesian_square_lin.py --arm rs --policyik-full --check-only
    python example/15_cartesian_square_lin.py --arm rs --policyik-full --no-local-pair --check-only
    python example/15_cartesian_square_lin.py --arm dm --sim
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example.b601_drawing import main as run


def main(argv=None):
    return run("rectangle", argv)


if __name__ == "__main__":
    raise SystemExit(main())
