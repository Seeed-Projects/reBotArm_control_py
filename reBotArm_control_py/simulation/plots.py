"""Headless plots derived from recorded packets and undelayed plant states."""
from pathlib import Path

import numpy as np

from .recordings import COLORS, LABELS, load_traces, profile_of, vectors

INK = "#112844"
GREY = "#485e78"
IDEAL = "#1c2d42"


def _series(ax, traces, signal, scale=1., *, window=(0., 2.4)):
    for group, trace in traces.items():
        t = trace["time_s"]
        y = trace[signal] if isinstance(signal, str) else signal(trace)
        keep = (t >= window[0]) & (t <= window[1])
        ax.plot(t[keep], y[keep] * scale, color=COLORS[group], lw=1.05,
                alpha=.86, label=f"{group}   {LABELS[group]}")
    ax.set_xlim(*window)


def _sheet(plt, profile, title, subtitle, rows, cols, *, width=15, height=10):
    fig, axes = plt.subplots(rows, cols, figsize=(width, height), squeeze=False)
    fig.text(.055, 1-.38/height, f"B601  /  {profile.upper()}     {title}", color=INK, weight="bold", size=18)
    fig.text(.055, 1-.68/height, subtitle, color=GREY, size=11)
    for ax in axes.flat:
        ax.grid(color="#e4eaf0", lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(color="#b8c4d3", labelsize=9)
        ax.margins(x=0, y=.09)
    return fig, axes


def _save(plt, fig, axes, path, *, legend=True):
    height = fig.get_figheight()
    if legend:
        entries = {}
        for ax in axes.flat:
            handles, names = ax.get_legend_handles_labels()
            entries.update(zip(names, handles))
        fig.legend(entries.values(), entries.keys(), bbox_to_anchor=(.05, 1-.79/height),
                   loc="upper left", frameon=False, ncols=5, borderaxespad=0, fontsize=10)
    fig.tight_layout(rect=(.02, .025, .99, 1-(1.25 if legend else .84)/height), h_pad=1.2, w_pad=1.8)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def _joints(plt, directory, profile, traces, case):
    frequency = round(1. / np.median(np.diff(next(iter(traces.values()))["time_s"])))
    fig, axes = _sheet(plt, profile, f"Joint motion  /  {case}",
                       f"MuJoCo states at {frequency} Hz. Acceleration and jerk use first differences. "
                       "Jerk uses a symmetric log scale outside ±100 rad/s³.", 6, 4, width=17, height=14)
    for j in range(6):
        for k, (name, unit) in enumerate((("q", "Position  /  rad"), ("dq", "Velocity  /  rad/s"),
                                          ("ddq", "Acceleration  /  rad/s²"), ("jerk", "Jerk  /  rad/s³"))):
            ax = axes[j, k]
            _series(ax, traces, f"{name}_{j+1}")
            if k == 3:
                ax.set_yscale("symlog", linthresh=100.)
            if k == 0:
                ax.set_ylabel(f"J{j+1}", rotation=0, labelpad=19, weight="bold", fontsize=13)
            if j == 0:
                ax.set_title(unit, loc="left", weight="bold", fontsize=11)
            if j == 5:
                ax.set_xlabel("Time  /  s")
    _save(plt, fig, axes, directory / f"{profile}_{case}_joints.png")


def _tcp(plt, directory, profile, traces):
    fig, axes = _sheet(plt, profile, "Tool position and tracking",
                       "One common 2 s SE(3) motion. Bottom right shows 3D displacement from each final 1 s mean.",
                       3, 3, height=10.8)
    first = next(iter(traces.values()))
    for j, label in enumerate("XYZ"):
        ax = axes[0, j]
        _series(ax, traces, f"tcp_m_{j+1}", 1000.)
        keep = first["time_s"] <= 2.4
        ax.plot(first["time_s"][keep], first[f"ideal_m_{j+1}"][keep] * 1000., "--", color=IDEAL,
                lw=1.1, label="Common path")
        ax.set_title(f"{label}  /  mm")
        _series(axes[1, j], traces, lambda r: r[f"tcp_m_{j+1}"] - r[f"ideal_m_{j+1}"], 1000.)
        axes[1, j].set_title(f"{label} − common {label}  /  mm")
    _series(axes[2, 0], traces, "ideal_mm")
    axes[2, 0].set_title("3D path error  /  mm")
    _series(axes[2, 1], traces, "ideal_deg")
    axes[2, 1].set_title("Rotation error  /  deg")
    for group, tr in traces.items():
        count = round(1. / np.median(np.diff(tr["time_s"])))
        xyz = vectors(tr, "tcp_m")[-count:]
        jitter = 1e6 * np.linalg.norm(xyz - xyz.mean(axis=0), axis=1)
        t = tr["time_s"][-count:] - tr["time_s"][-1]
        axes[2, 2].plot(t, jitter, color=COLORS[group], alpha=.8, lw=1.)
    axes[2, 2].set_title("Holding jitter  /  µm")
    for ax in axes[2]:
        ax.set_xlabel("Time  /  s")
    axes[2, 2].set_xlabel("Time from end  /  s")
    _save(plt, fig, axes, directory / f"{profile}_tcp.png")


def _torque(plt, directory, profile, traces):
    fig, axes = _sheet(plt, profile, "Drive output and feedforward",
                       "Left in each pair is simulated drive torque. Right is the feedforward packet. "
                       "POS_VEL has no feedforward field.", 4, 4, width=16.5, height=10.8)
    for j in range(6):
        for offset, key in enumerate(("tau", "ff")):
            ax = axes[j // 2, (j % 2)*2 + offset]
            _series(ax, traces, f"{key}_{j+1}")
            kind = "feedforward" if offset else "drive"
            ax.set_title(f"J{j+1}  {kind}  /  N m", loc="left", weight="bold", fontsize=10)
    for ax, (field, title) in zip(axes[3], (("ideal_mm", "Common path  /  mm"),
                                             ("tracking_mm", "Packet tracking  /  mm"),
                                             ("ideal_deg", "Common angle  /  deg"),
                                             ("goal_mm", "Final approach  /  mm"))):
        _series(ax, traces, field, window=(1.8, 4.) if field == "goal_mm" else (0., 2.4))
        ax.set_title(title, loc="left", weight="bold", fontsize=10)
        ax.set_xlabel("Time  /  s")
    _save(plt, fig, axes, directory / f"{profile}_torque.png")


def _path(plt, directory, profile, cases):
    fig, axes = _sheet(plt, profile, "Straight motion and replanning",
                       "Distance to the finite start–goal segment includes overshoot. "
                       "Dashed lines mark requests during motion.", 2, 3, height=7.7)
    for j, case in enumerate(("line", "pose_line")):
        traces = cases[case]
        for group, tr in traces.items():
            points = vectors(tr, "tcp_m") * 1000.
            ref = vectors(tr, "tcp_ref_m") * 1000.
            segment = ref[-1] - ref[0]
            factor = np.clip((points - ref[0]) @ segment / (segment @ segment), 0., 1.)
            err = np.linalg.norm(points - (ref[0] + factor[:, None] * segment), axis=1)
            axes[0, j].plot(tr["time_s"], err, lw=1.3, color=COLORS[group],
                            label=f"{group}   {LABELS[group]}")
            axes[1, j].plot(points[:, 0], points[:, 1], lw=1.5, color=COLORS[group])
        axes[0, j].set_xlim(0., 3.)
        axes[0, j].set_xlabel("Time  /  s")
        axes[0, j].set_title(("Fixed orientation" if j == 0 else "Changing orientation") + "  /  mm")
        axes[1, j].plot(ref[[0, -1], 0], ref[[0, -1], 1], lw=1., ls="--", color=IDEAL, label="Segment")
        axes[1, j].set_xlabel("X  /  mm")
        axes[1, j].set_ylabel("Y  /  mm")
        axes[1, j].set_title("TCP projection")
    for i, name in enumerate(("dq", "ddq")):
        ax = axes[i, 2]
        _series(ax, cases["retarget"], f"{name}_1", window=(0., 3.2))
        for t in (.32, .82):
            ax.axvline(t, ls="--", lw=1., color=GREY)
        ax.set_title("Retarget J1  /  " + ("rad/s" if i == 0 else "rad/s²"))
        ax.set_xlabel("Time  /  s")
    _save(plt, fig, axes, directory / f"{profile}_line.png")


def _overview(plt, directory, rows):
    timed = [r for r in rows if r["case"] == "timed" and "common_rms_mm" in r]
    if not timed:
        return
    profiles = list(dict.fromkeys(profile_of(r) for r in timed))
    fig, axes = _sheet(plt, f"{1000 / timed[0]['period_ms']:g} Hz", "Matched 2 s motion",
                       "Shared ideal path and gains within each mode. "
                       "Jerk is computed from the simulated drive state. Smaller values indicate less error or jerk.",
                       len(profiles), 3, width=14, height=2.4*len(profiles)+1.5)
    for i, profile in enumerate(profiles):
        sample = [r for r in timed if profile_of(r) == profile]
        groups = [r["group"] for r in sample]
        for col, (field, title) in enumerate((("common_rms_mm", "Path RMS  /  mm"),
                                              ("final_mm", "Final position  /  mm"),
                                              ("peak_jerk", "Peak jerk  /  rad/s³"))):
            ax = axes[i, col]
            values = [r[field] for r in sample]
            bars = ax.barh(groups, values, height=.58, color=[COLORS[g] for g in groups])
            ax.bar_label(bars, labels=[f"{v:.4g}" for v in values], padding=4, fontsize=10)
            ax.set_xlim(0, max(values)*1.34 + 1.e-8)
            ax.invert_yaxis()
            ax.grid(False, axis="y")
            if col == 0:
                ax.set_ylabel(profile.upper(), weight="bold", labelpad=12)
            if i == 0:
                ax.set_title(title, weight="bold", loc="left")
    _save(plt, fig, axes, directory / "overview.png", legend=False)


def generate(directory, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = Path(directory) / "plots"
    destination.mkdir(exist_ok=True)
    rows = report["runs"]
    with plt.rc_context({"font.family": "DejaVu Sans", "axes.spines.right": False,
                         "axes.spines.top": False, "axes.edgecolor": "#c5d0df",
                         "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "xtick.color": GREY, "ytick.color": GREY, "axes.titlesize": 11}):
        _overview(plt, destination, rows)
        for profile in report["metadata"]["profiles"]:
            print("Plotting", profile, flush=True)
            for case in ("large", "timed"):
                traces = load_traces(directory, rows, profile, case)
                if traces:
                    _joints(plt, destination, profile, traces, case)
                    if case == "timed":
                        _tcp(plt, destination, profile, traces)
                        _torque(plt, destination, profile, traces)
            samples = {case: load_traces(directory, rows, profile, case)
                       for case in ("line", "pose_line", "retarget")}
            if all(samples.values()):
                _path(plt, destination, profile, samples)
