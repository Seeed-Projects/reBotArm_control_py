"""Read recorded numerical results. No controller or hardware is instantiated."""
import gzip
import json
from pathlib import Path

import numpy as np

COLORS = {"A": "#b54a21", "B": "#2859b5", "C": "#007868", "C2": "#8642a2",
          "B+": "#0d7ba8", "C+": "#719520", "Bv": "#007868"}
LABELS = {"A": "Legacy", "B": "Smooth", "C": "Smooth + URDF",
          "C2": "Smooth + URDF + NPZ", "B+": "B + payload", "C+": "C + payload", "Bv": "Smooth + phase lead"}


def results(directory):
    return json.loads((Path(directory) / "results.json").read_text(encoding="utf-8"))


def profile_of(row):
    return f"{row['variant']}-{row['mode']}"


def trace_path(directory, row):
    return Path(directory) / f"{profile_of(row)}_{row['case']}_{row['group']}.csv.gz"


def load_traces(directory, rows, profile, case, groups=None):
    """Keep CSV fields in separate arrays and preserve SI units."""
    traces = {}
    for row in rows:
        if profile_of(row) != profile or row["case"] != case or (groups and row["group"] not in groups):
            continue
        path = trace_path(directory, row)
        if not path.is_file() or not row.get("samples") or row.get("fault"):
            continue
        with gzip.open(path, "rt") as csv:
            fields = csv.readline().strip().split(",")
            array = np.loadtxt(csv, delimiter=",", ndmin=2)
        if (array.shape != (row["samples"], len(fields)) or not np.isfinite(array).all()
                or np.any(np.diff(array[:, 0]) <= 0)):
            raise ValueError(f"Invalid trace {path}")
        traces[row["group"]] = dict(zip(fields, array.T))
    return traces


def vectors(trace, name, n=3):
    return np.column_stack([trace[f"{name}_{i+1}"] for i in range(n)])
