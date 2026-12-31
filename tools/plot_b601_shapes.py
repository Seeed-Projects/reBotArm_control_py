"""Plot examples 14/15 from saved feedback only. No SDK or devices required."""
import argparse
import csv
import gzip
from pathlib import Path
import sys

import numpy as np


class NoDrawingSamples(ValueError):
    """A valid log can end before the first drawing command."""


def load_groups(path):
    """Group four consecutive edges, and keep each orbit and cycle separate."""
    groups = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        needed = {"cycle", "step", "t_s", "phase", "arm", "mode", "rate_hz", "tracking_mm", "shape_mm",
                  *(prefix + axis + "_mm" for prefix in ("", "ref_") for axis in "xyz")}
        if not needed.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} 缺少案例 14/15 日志列")
        for row in reader:
            step = row["step"]
            if step in ("CENTER", "HOLD", "HOME") or step.endswith("_START"):
                continue
            name = step.split("_E")[0] if step.startswith(("FRONT_E", "BASE_E")) else step
            groups.setdefault((int(row["cycle"]), name), []).append(row)
    if not groups:
        raise NoDrawingSamples(f"{path} 没有图形段，检查同名 .status.json 或终端报错")
    return groups


def plot(path, out=None):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    groups = load_groups(path)
    first = next(iter(groups.values()))[0]
    source = "MuJoCo encoder FK" if "sim_q_1" in first else "Encoder FK"
    mode = first["mode"].upper().replace("POSVEL", "POS_VEL")
    profile = f"B601-{first['arm'].upper()}  /  {mode}  /  {float(first['rate_hz']):g} Hz"
    dest = out if out is not None else path.parent
    dest.mkdir(exist_ok=True, parents=True)
    stem = path.name.split(".csv")[0]
    for (cycle, name), rows in groups.items():
        def series(key):
            return np.array([float(r[key]) if r[key] else np.nan for r in rows])

        time = series("t_s")
        error = series("shape_mm")
        tracking = series("tracking_mm")
        if name in ("CIRCLE-YZ", "FRONT"):
            axes = "yz"
        elif name in ("CIRCLE-XY", "BASE"):
            axes = "xy"
        else:
            axes = None
        fig = Figure(figsize=(11, 4.5), dpi=150, layout="constrained", facecolor="white")
        FigureCanvasAgg(fig)
        left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": (1, 1.6)})
        ink, green, blue = "#18394d", "#008675", "#2474b2"
        fig.suptitle(f"{profile}     |     {name}    {cycle:02d}     |     {source}", color=ink, weight="bold")
        for ax in (left, right):
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(colors=ink)
            ax.grid(True, color="#e1e9ee", linewidth=.7)
            ax.set_axisbelow(True)
        if axes:
            x, y = axes
            left.plot(series(f"ref_{x}_mm"), series(f"ref_{y}_mm"), color="#b1beca", lw=4, label="Reference")
            left.plot(series(f"{x}_mm"), series(f"{y}_mm"), color=green, lw=1.5, label="Encoder FK")
            left.set_aspect("equal", "box")
            left.set_xlabel(x.upper() + " (mm)")
            left.set_ylabel(y.upper() + " (mm)")
            left.margins(.13)
        else:
            for axis, color in zip("xyz", (blue, green, "#b25a24")):
                left.plot(time, series(f"{axis}_mm") - series(f"ref_{axis}_mm"), color=color, label=axis.upper())
            left.set_xlabel("Time (s)")
            left.set_ylabel("TCP displacement (mm)")
            left.legend(ncols=3, frameon=False)
        right.plot(time, tracking, lw=1.2, color=blue, label="Time-aligned tracking")
        right.plot(time, error, lw=1.6, color=green, label="Geometry")
        right.set_xlabel("Time (s)")
        right.set_ylabel("Error (mm)")
        right.set_ylim(0., 1.28 * max(.001, np.nanmax(np.r_[tracking, error])))
        right.legend(ncols=2, loc="upper center", bbox_to_anchor=(.5, 1.0), frameon=False, fontsize=9)
        active = series("phase") < 1.
        shape = error[active]
        value = f"{np.nanmax(shape):.3f} mm" if np.isfinite(shape).any() else "n/a"
        moving = tracking[active]
        rms = np.sqrt(np.mean(moving**2)) if moving.size else np.nan
        if axes:
            left.set_title("Reference (grey)  /  encoder FK (green)", fontsize=10, color=ink)
        right.set_title(f"In motion     /     Geometry peak   {value}       Tracking RMS   {rms:.3f} mm",
                        fontsize=10, color=ink)
        target = dest / f"{stem}-{cycle:02d}-{name}.png"
        fig.savefig(target)
        fig.clear()
        print(f"{target}   {len(rows)} samples   peak {value}   RMS {rms:.3f} mm")
        yield target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="One or more 14/15 CSV or CSV.GZ logs")
    parser.add_argument("--out", type=Path, help="PNG directory, default next to each log")
    args = parser.parse_args(argv)
    rendered = 0
    for source in args.files:
        try:
            rendered += len(list(plot(source, args.out)))
        except NoDrawingSamples as exc:
            print(f"跳过 {exc}", file=sys.stderr)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
    if not rendered:
        parser.error("所选日志均未记录图形运动")


if __name__ == "__main__":
    main()
