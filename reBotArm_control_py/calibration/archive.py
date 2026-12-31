"""Separate acquisition records and atomic publication of model/profile files."""
import csv
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .procedure import fit_passes
from .profile import MITProfile
from .ripple import with_ripple
from .session import COLUMNS, Trace
from ..dynamics.motion import MotionDynamics


def _stamp():
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


class TrialLog:
    def __init__(self, root, ctrl, args):
        label = "13" if ctrl.calibrating else "14"
        self.path = Path(root) / f"{_stamp()}-{ctrl.dynamics.variant}-{label}"
        self.path.mkdir(parents=True, exist_ok=False)
        self.number = 0
        self.pending = None
        self.info = {"example": int(label), "arm": ctrl.dynamics.variant,
                     "urdf_sha256": ctrl.dynamics.urdf_sha256,
                     "profile_sha256": ctrl.mit_profile_sha256,
                     "rate_hz": ctrl.rebotarm.rate, "arguments": vars(args)}
        self.status("prepared")
        print(f"采集日志 {self.path}", flush=True)

    def status(self, state, **extra):
        doc = dict(self.info, result=state, updated=datetime.now().isoformat(), **extra)
        path = self.path/"status.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2, default=str)+"\n",
                       encoding="utf-8")
        tmp.replace(path)

    def note(self, event, **record):
        with (self.path/"events.jsonl").open("a", encoding="utf-8") as f:
            line = {"event": event, "time": datetime.now().isoformat(), **record}
            f.write(json.dumps(line, allow_nan=False, ensure_ascii=False)+"\n")

    def write_rows(self, name, rows, checkpoint=None):
        with (self.path/name).open("x", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(COLUMNS)
            for i, row in enumerate(rows):
                if checkpoint is not None and i % 16 == 0:
                    checkpoint()
                writer.writerow(row)

    def take(self, ctrl, sweep, stage):
        j = sweep.axis
        self.number += 1
        name = f"{self.number:03d}-J{j+1}-{stage}-{sweep.name}.csv"
        print(f"[{self.number}] J{j+1}  {stage} {sweep.name}  ±{sweep.amplitude_deg:g}°  "
              f"{sweep.speed_deg_s:g}°/s  Kp/Kd={ctrl.profile.kp[j]:g}/{ctrl.profile.kd[j]:g}  "
              f"{sweep.path.duration:.1f} s", flush=True)
        self.note("begin", file=name, axis=j+1, phase=stage, name=sweep.name,
                  duration_s=sweep.path.duration, speed_deg_s=sweep.speed_deg_s,
                  amplitude_deg=sweep.amplitude_deg)
        self.pending = name
        trace = ctrl.record(sweep)
        self.write_rows(name, ctrl.rows, ctrl._yield_to_servo)
        self.note("complete", file=name, samples=len(ctrl.rows),
                  muted=bool(ctrl._drive.guard.muted[j]))
        self.pending = None
        return trace

    def failed(self, ctrl, exc):
        if self.pending is not None and ctrl.rows:
            self.write_rows("partial-" + self.pending, ctrl.rows)
        self.status("interrupted" if isinstance(exc, KeyboardInterrupt) else "error",
                    reason=str(exc) or type(exc).__name__, pending=self.pending,
                    home_confirmed=ctrl.home_confirmed if ctrl._trim.feedback_hold else None,
                    home_attempts=ctrl.home_attempts, home_issue=ctrl.home_issue,
                    last_error=ctrl.last_error, temperature=ctrl.rebotarm.temperature_stop_reason)


def refit(directory, ctrl, axes):
    """Refit only pairs with both completion events from this model's stage 13."""
    doc = json.loads((directory/"status.json").read_text(encoding="utf-8"))
    if (doc["example"] != 13 or doc["urdf_sha256"] != ctrl.dynamics.urdf_sha256
            or doc["arm"] != ctrl.dynamics.variant):
        raise ValueError("记录与本次输入的机型或辨识文件不匹配")
    events = [json.loads(line) for line in (directory/"events.jsonl").read_text(encoding="utf-8").splitlines()]
    completed = {event["file"]: event["samples"] for event in events if event["event"] == "complete"}
    found = {}
    for info in events:
        if info["event"] != "begin" or info["file"] not in completed or info["axis"]-1 not in axes:
            continue
        name = info["file"]
        if Path(name).name != name or not name.endswith(".csv"):
            raise ValueError("无效采集路径")
        with (directory/name).open(encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            if tuple(next(reader, ())) != COLUMNS:
                raise ValueError(f"记录格式不匹配 {name}")
            x = np.array(list(reader), dtype=float)
        if len(x) != completed[name]:
            raise ValueError(f"记录已截断 {name}")
        found[info["axis"]-1, info["name"]] = Trace(x)
    results = {}
    for j in axes:
        if not all((j, k) in found for k in ("forward", "reverse")):
            raise ValueError(f"J{j+1} 缺少完整的正反扫动记录")
        results[j] = fit_passes([found[j, k] for k in ("forward", "reverse")], ctrl.dynamics.variant, j)
    return results


def check_destination(ctrl, source, output):
    """Check output type and directory before collecting, then again before publishing."""
    source, output = Path(source), Path(output)
    if output.resolve() == source.resolve():
        raise ValueError("请保留原辨识文件")
    if output.exists():
        if ctrl.calibrating:
            previous = MotionDynamics(ctrl._model, output)
            if not any(previous.ripple_terms):
                raise ValueError("不会覆盖未加齿槽项的原始辨识文件，请选择另一输出路径")
        else:
            # An older derived profile may carry the previous 13 digest.
            # Only a load for motion requires that digest to match exactly.
            previous, _ = MITProfile._decode(output)
            if previous.arm != ctrl.dynamics.variant:
                raise ValueError("输出文件属于另一机型")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent):
        pass


def publish(ctrl, source, result, output, backup=True):
    """Read back with the actual SDK before replacing a previous *derived* file."""
    source, output = Path(source), Path(output)
    check_destination(ctrl, source, output)
    raw = source.read_bytes()
    digest = ctrl.dynamics.urdf_sha256
    if sha256(raw).hexdigest() != digest:
        raise ValueError("采集期间输入 URDF 已变化，未发布")
    blob = with_ripple(raw, digest, result) if ctrl.calibrating else ctrl.check(result).encode()
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=output.suffix, delete=False) as f:
        temporary = Path(f.name)
        try:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
            if ctrl.calibrating:
                check = MotionDynamics(ctrl._model, temporary)
                if (check.urdf_kind != ctrl.dynamics.urdf_kind
                        or not np.array_equal(check.fc, ctrl.dynamics.fc)
                        or not np.array_equal(check.fv, ctrl.dynamics.fv)
                        or not np.array_equal(check.gravity(ctrl.base), ctrl.dynamics.gravity(ctrl.base))):
                    raise ValueError("齿槽标定后动力学参数不一致")
            else:
                check, _ = MITProfile.read(temporary, ctrl.dynamics, ctrl._arm_group, ctrl.rebotarm.rate)
                if check != result:
                    raise ValueError("调参文件回读与实测结果不一致")
            if backup and output.exists():
                saved = output.with_name(f"{output.name}.{_stamp()}.bak")
                shutil.copy2(output, saved)
                print(f"上一版结果已备份至 {saved}")
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"已保存并回读 {output}  SHA256 {sha256(blob).hexdigest()[:12]}", flush=True)
    return sha256(blob).hexdigest()
