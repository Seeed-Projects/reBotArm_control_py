#!/usr/bin/env python3
"""B601-RS 六轴力矩、电流和采样周期诊断。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.diagnostics.torque_diagnostics import main


if __name__ == "__main__":
    raise SystemExit(main("rs"))
