#!/usr/bin/env python3
"""RS 多姿态六轴双向采集，转为 hopcan 静态辨识 CSV，保留本机运动保护。"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
import time

import numpy as np
from motorbridge import CallError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.diagnostics import torque_diagnostics as diag
from tools.identification.gravity_route import SurveyRoute
from tools.identification.gravity_survey import AUTO_COLUMNS, stable_batches

ROOT = Path("logs/gravity_survey/rs/hopcan")
FOLDED_PLAN = Path(__file__).resolve().parent / "plans" / "rs_folded.csv"
FOLDED_ORDERS = tuple(range(120, 130))
JOINTS = [f"joint{i}" for i in range(1, 7)]
# hopcan/Static-Parameter-Identification ca54cb2, config/rebotRS.yaml
LOW = np.array([-2.6, 0., 0., -1.57, -1.57, -2.6])
HIGH = np.array([2.6, 3.14, 3.14, 1.57, 1.57, 2.6])
FRAMES = 50


def read_plan(path, orders):
    with path.open(encoding="utf-8-sig", newline="") as f:
        poses = {}
        for row in csv.DictReader(f):
            order = int(row["order"])
            if order in poses:
                raise ValueError(f"计划中序号重复 · {order}")
            poses[order] = np.array([float(row["q_" + j]) for j in JOINTS])
            if not np.isfinite(poses[order]).all():
                raise ValueError(f"测点 {order} 存在非有限角度")
    if len(orders) != len(set(orders)) or not set(orders).issubset(poses):
        raise ValueError("测点序号缺失或重复")
    return {i: poses[i] for i in orders}


class StaticRoute(SurveyRoute):
    def __init__(self, cfg, joints, model, poses):
        super().__init__("rs", cfg, joints, model, 1.3, 2)
        self.centers = poses
        self.trials = {}

    def build_stops(self, start):
        self.poses = {"near_zero": start}
        for order, center in self.centers.items():
            for sign, label in ((-1, "dec"), (1, "inc")):
                via = np.clip(center - sign * .10, LOW + .06, HIGH - .06)
                if not np.all(sign * (center - via) >= .03):
                    raise ValueError(f"测点 {order} 缺少双向接近空间")
                name = f"{order}_{label}"
                self.poses["via_" + name] = via
                self.poses[name] = center
                self.trials[name] = (order, sign)
        self.names = list(self.poses)
        self.stops = [(name, False) for name in self.names] + [("near_zero", True)]


def export_pairs(rows, program, path, epoch):
    # Only use matching, contiguous holds. Never average the support torque command.
    pairs = {}
    by_pose = {}
    for row in rows:
        by_pose.setdefault(row.get("pose"), []).append(row)
    for name, (order, sign) in program.trials.items():
        trial = by_pose.get(name)
        if not trial:
            continue
        try:
            batches = stable_batches(trial, "hold")
        except ValueError:
            continue
        if len(batches) < FRAMES:
            continue
        window = batches[:FRAMES]
        if any([r["joint"] for r in b] != JOINTS or any(r["state"] != 2 for r in b) for b in window):
            continue
        q = np.array([[r["status_rad"] for r in b] for b in window])
        tau = np.array([[r["feedback_nm"] for r in b] for b in window])
        via = [r["status_rad"] for r in by_pose.get("via_" + name, []) if r["phase"] == "waypoint"]
        if not via or not np.all(sign * (q.mean(0) - np.reshape(via, (-1, 6))[-1]) > 0):
            continue
        stamp = epoch + window[-1][0]["sample_s"]
        pairs.setdefault(order, []).append((stamp, *q.mean(0), *tau.mean(0), *([sign] * 6)))
        print(name, "实测角度 °", np.round(np.degrees(q.mean(0)), 3),
              "反馈 N·m", np.round(tau.mean(0), 3))
    count = 0
    with path.open("x", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["timestamp", *JOINTS, *("t_" + j for j in JOINTS), *("dir_" + j for j in JOINTS)])
        for order, pair in pairs.items():
            if len(pair) == 2 and np.all(np.abs(np.subtract(pair[0][1:7], pair[1][1:7])) < .06):
                out.writerows(pair)
                count += 1
                print("完整有效配对", order)
    print(f"导出 {count}/{len(program.centers)} 对 · {path}")
    return count


def run(args):
    cfg, joints, model = diag.load_setup("rs", args.gravity_model)
    poses = read_plan(args.plan, args.orders)
    program = StaticRoute(cfg, joints, model, poses)
    print("RS ·", args.channel, "· 六轴双向采集 ·", args.orders, "· 不控制夹爪")
    if args.dry_run:
        program.plan(np.zeros(6))
        return
    if not sys.stdin.isatty():
        raise RuntimeError("实机需要交互终端")
    folder = ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print("日志目录", folder, flush=True)
    records = []
    failure = None
    epoch = time.time() - time.monotonic()
    args.gravity, args.duration = True, program.duration
    with (folder / "raw.csv").open("x", newline="", encoding="utf-8") as stream:
        try:
            diag.acquire(cfg, joints, model, args.channel, args, records, verify_disabled=True, program=program)
        except RuntimeError as error:
            # A failed return must still be reported, independently of the
            # validity of holds completed before the return.
            if (len(records) < 6 or not all(r["phase"] == "postcheck" and r["state"] == 0
                                             for r in records[-6:])):
                raise
            failure = error
        finally:
            for row in records:
                for k in ("pose", "target_rad", "kp", "kd", "rejected_mech_pos_rad"):
                    row.setdefault(k, None)
            diag.write_samples(records, stream, names=AUTO_COLUMNS)
    if failure or program.cancelled:
        if any(r["phase"] == "hold" for r in records):
            try:
                export_pairs(records, program, folder / "rs_joint_angles_partial.csv", epoch)
            except (ValueError, OSError) as error:
                print(f"部分数据导出失败 · {error}", file=sys.stderr)
        raise failure or RuntimeError("采集提前结束，保留原始日志")
    count = export_pairs(records, program, folder / "rs_joint_angles.csv", epoch)
    if count != len(poses):
        raise RuntimeError("部分配对不完整，已剔除")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    diag.add_gravity_option(parser, "rs")
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--plan", type=Path, help="指定 --orders 对应的 Hopcan 计划 CSV")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--orders", nargs="+", type=int, help="按顺序选取测点")
    group.add_argument("--folded", action="store_true", help="选取折叠区补采计划全部 10 个测点")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.folded:
        if args.plan is not None:
            parser.error("--folded 使用内置计划，不能同时指定 --plan")
        args.orders = list(FOLDED_ORDERS)
    if args.plan is None:
        folded = set(args.orders).intersection(FOLDED_ORDERS)
        if folded and folded != set(args.orders):
            parser.error("原计划和折叠区补采计划请分开选择，未验证跨计划的转场")
        args.plan = FOLDED_PLAN if folded else ROOT / "rs_hw_static_plan.csv"
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.plan.resolve() == FOLDED_PLAN:
        print("RS 折叠区补采 · 固定夹爪模型在进出零位时预测 link2 与 link5 轻微重叠，"
              "请先核实实际间隙。")
    try:
        run(args)
    except (CallError, RuntimeError, ValueError, OSError, KeyError, EOFError) as error:
        sys.exit(f"静态采集结束 · {error}")
