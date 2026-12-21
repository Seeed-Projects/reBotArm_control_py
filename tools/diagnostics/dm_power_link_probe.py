#!/usr/bin/env python3
"""Disabled-only B601-DM serial probe. All traffic is status or register reads."""
import argparse
import csv
import math
from datetime import datetime
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from example.rs_hand_guidance import Controller, DMFeedbackGroup, load_cfg, read_dm_batch


def probe(bus, joints, writer, cycles):
    group = DMFeedbackGroup([bus.add_damiao_motor(j.motor_id, j.feedback_id, j.model)
                             for j in joints], bus)

    def read_disabled():
        return read_dm_batch(group, joints, False, time.monotonic() + .100)[0]

    initial = read_disabled()
    print("六轴失能已确认，仅查询状态和寄存器。请保持机械支撑和静止。", flush=True)
    limits = []
    for j, motor in zip(joints, group):
        uv, ov = (motor.damiao_get_param_f32(rid, 100) for rid in (0, 29))
        host, ident, timeout, sw, br, sub = (motor.damiao_get_param_u32(rid, 100)
                                              for rid in (7, 8, 9, 14, 35, 36))
        print(j.name, f"UV={uv:g} OV={ov:g} host={host} id={ident} TIMEOUT={timeout} "
              f"sw={sw} can_br={br} sub_ver={sub}", flush=True)
        if (ident, host) != (j.motor_id, j.feedback_id) or not 0 < uv < ov < math.inf:
            raise RuntimeError(f"{j.name} ID 或电压阈值异常")
        limits.append((uv, ov))
    writer.writerow(["wall_s", "elapsed_s", "period_ms", "cycle", "wait1_ms", "wait2_ms",
                     "voltage_joint", "vbus_v", "reg_ms", "recovered_batches",
                     *(f"seq{i}" for i in range(1, 7)), *(f"deg{i}" for i in range(1, 7))])
    start = time.monotonic()
    for period in (.0235, .012):
        waits = []
        volts = [[] for _ in joints]
        before = group.recoveries
        for k in range(cycles):
            began = time.monotonic()
            # Replace the six MIT writes with six status queries of equal wire length.
            read_disabled()
            first = group.last_wait * 1e3
            states = read_disabled()
            second = group.last_wait * 1e3
            i = k % len(joints)
            t = time.monotonic()
            voltage = group[i].damiao_get_param_f32(60, 100)
            now = time.monotonic()
            writer.writerow([time.time(), now - start, period * 1000, k, first, second,
                             i + 1, voltage, (now - t) * 1e3, group.recoveries,
                             *(s.feedback_sequence for s in states),
                             *(math.degrees(s.state.pos) for s in states)])
            if not limits[i][0] < voltage < limits[i][1]:
                raise RuntimeError(f"{joints[i].name} 母线电压异常 {voltage:g} V")
            waits.extend((first, second))
            volts[i].append(voltage)
            time.sleep(max(0., began + period - time.monotonic()))
        print(f"周期目标 {period*1000:g} ms，{len(waits)} 批，等待 P50/P99/max ms "
              f"{np.percentile(waits, [50, 99, 100]).round(3)}，补查恢复 {group.recoveries - before} 批")
        for j, v in zip(joints, volts):
            print(j.name, f"n={len(v)}，电压 min/mean/max {min(v):.3f}/{np.mean(v):.3f}/{max(v):.3f} V")
    final = read_disabled()
    print("末批状态", [s.state.status_code for s in final], "序号总增量",
          [s.feedback_sequence - old.feedback_sequence for s, old in zip(final, initial)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=1200, help="每阶段循环次数，至少 6 次")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.cycles < 6:
        parser.error("每阶段至少循环 6 次")
    cfg = load_cfg("rebotarm_dm.yaml")
    joints = [j for j in cfg["joints"] if j.name in cfg["groups"]["arm"]["joints"]]
    if len(joints) != 6 or any(j.vendor != 'damiao' for j in joints) or not cfg["channel"].startswith("/dev/"):
        parser.error("需要六轴 DM 串口配置")
    path = args.output or Path("logs") / f"dm_power_link_{datetime.now():%Y%m%d_%H%M%S}.csv"
    path.parent.mkdir(exist_ok=True, parents=True)
    print("CSV", path)
    with path.open("x", newline="", encoding="utf-8", buffering=1) as file:
        bus = Controller.from_dm_serial(cfg["channel"], 921600)
        try:
            probe(bus, joints, csv.writer(file), args.cycles)
        finally:
            bus.close()


if __name__ == "__main__":
    main()
