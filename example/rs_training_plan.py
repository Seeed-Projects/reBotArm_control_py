"""Local adaptation of the pinned Hopcan RS plan for example 13.

The original fourth excitation folds the gripper towards the upper arm.
Measured poses from both speeds showed mesh overlap near this segment.
Never join the two sides of that gap as raw samples.
"""
import json
import runpy

import numpy as np


# Zero-based, stationary knots in the SHA-verified 50 Hz training CSV.
# Segment 3 ends at 33 s. Segment 5 starts at 46 s. The two transitions
# around segment 4 are part of the exclusion, even at a different speed.
END_2, START_3, END_3, START_5 = 1125, 1250, 1650, 2300
KEEP = (slice(None, END_3 + 1), slice(START_5, None))
CUTOFF_HZ = 2.5
TRIM = 100
# All housing/link mesh pairs that intersected when evaluating the two
# recorded RS encoder traces (0.5x and 1.0x). Check every collision pair
# for contact. Use this subset only for the additional distance report.
FOLD_PAIRS = (("gripper_end_0", "link2_2"), ("gripper_end_1", "link2_1"),
              ("gripper_end_2", "link1_0"), ("gripper_end_2", "link2_2"))


def original(source, split):
    return np.loadtxt(source / f"result/generate_traj/rs_{split}_traj.csv",
                      delimiter=",", skiprows=1)


def training_plan(plan):
    """Retain excitations 1–3 and 5–6 at their original sample interval."""
    t, q = plan[:, 0], plan[:, 1:]
    # A direct 3 -> 5 interpolation exceeds the original 0.50 m horizontal
    # reach. Retrace the existing 2 -> 3 transition to the stationary centre
    # of 2, then use Hopcan's rest-to-rest quintic to the centre of 5.
    steps = START_3 - END_2
    back = q[END_2:START_3][::-1]  # exclude the shared endpoint at 3
    u = np.arange(1, steps, dtype=float)[:, None] / steps
    blend = u**3 * (10 + u * (-15 + 6 * u))
    forward = q[END_2] + blend * (q[START_5] - q[END_2])
    positions = np.vstack((q[KEEP[0]], back, forward, q[KEEP[1]]))
    return np.column_stack((t[:len(positions)], positions))


def write_plan(source, split, path):
    """Use the same serialized commands for offline preview and real collection."""
    plan = original(source, split)
    if split == "train":
        plan = training_plan(plan)
        print(f"RS 训练 · 已移除原第 4 段及进出过渡，保留 1、2、3、5、6 段 · {len(plan)} 点",
              flush=True)
    with path.open("x", encoding="utf-8") as stream:
        np.savetxt(stream, plan, delimiter=",", fmt=["%.6f"] + ["%.8f"] * 6,
                   header="time,joint1,joint2,joint3,joint4,joint5,joint6", comments="")
    return np.loadtxt(path, delimiter=",", skiprows=1)


def inspect_fold(points, urdf_path):
    """Offline mesh check and distance at command knots for the observed contacts."""
    import pinocchio as pin
    from reBotArm_control_py.trajectory.collision import CollisionChecker

    guard = CollisionChecker(urdf_path)
    geometry = guard.geometry
    objects = geometry.geometryObjects
    indices = {frozenset((objects[p.first].name, objects[p.second].name)): i
               for i, p in enumerate(geometry.collisionPairs)}
    try:
        pairs = [indices[frozenset(key)] for key in FOLD_PAIRS]
    except KeyError as exc:
        raise ValueError("RS 模型缺少待核对的夹爪座与连杆碰撞网格") from exc
    if not len(points):
        raise ValueError("RS 指令点为空")
    guard.validate(points[0])
    data = guard.model.createData()
    placements = pin.GeometryData(geometry)
    q = np.zeros(guard.model.nq)
    nearest = float("inf")
    for i, point in enumerate(points):
        if i and not guard.edge_clear(points[i - 1], point):
            raise ValueError(f"RS 轨迹第 {i} 至 {i+1} 个指令点之间检出模型碰撞")
        q[:6] = point
        pin.updateGeometryPlacements(guard.model, data, geometry, placements, q)
        for pair in pairs:
            nearest = min(nearest, pin.computeDistance(geometry, placements, pair).min_distance)
    return nearest


def _regression_input(preprocess, record, slices, dest):
    """Filter and differentiate each continuous run independently using Hopcan."""
    blocks = []
    with np.load(record, allow_pickle=False) as rec:
        for span in slices:
            raw = dict(path=str(record), torque_source="tau", qvel=None, qacc=None,
                       time=rec["time"][span], qpos=rec["qpos"][span], tau=rec["tau"][span])
            blocks.append(preprocess(raw, vel_mode="diff", filter_cutoff=CUTOFF_HZ,
                                     trim_edges=TRIM, resample_uniform=True))

    # The real-mode CLI otherwise re-interpolates across a timestamp gap.
    # These are regression rows, never a motion plan. Supply both derivatives
    # so raw mode does no differencing, and keep the original time mapping.
    fields = {key: np.concatenate([b[key] for b in blocks])
              for key in ("qpos", "qvel", "qacc", "tau")}
    times = np.concatenate([b["time"] for b in blocks])
    lengths = [len(b["time"]) for b in blocks]
    with dest.open("xb") as stream:
        np.savez(stream, **fields, time=np.arange(len(times)) / blocks[0]["fs"],
                 source_time=times, source_path=str(record), block_lengths=lengths,
                 cutoff_hz=CUTOFF_HZ, trim_each_end=TRIM)
    return lengths


def fit_inputs(source, records, folder):
    """Exclude the same motion from legacy full-route recordings at any speed."""
    with np.load(records[0], allow_pickle=False) as train:
        actual = train["q_des"]
    old = original(source, "train")[:, 1:]
    # The collector reads an eight-decimal CSV. Accept the full-precision
    # equivalent from the upstream NPZ as well, without matching by size alone.
    if actual.shape != old.shape or not np.allclose(actual, old, rtol=0, atol=5.1e-9):
        return records, ["--vel-mode", "diff", "--trim-edges", str(TRIM),
                         "--filter-cutoff", str(CUTOFF_HZ)]

    # The caller verified the pinned script's digest before loading its functions.
    preprocess = runpy.run_path(str(source / "src/identify_dynamics.py"))["preprocess_dataset"]
    train, val = (folder / f"rs_{split}_regression.npz" for split in ("train", "val"))
    lengths = _regression_input(preprocess, records[0], KEEP, train)
    # The CLI shares preprocessing flags across splits. Apply exactly the
    # usual single-block preprocessing to the unchanged validation recording.
    val_lengths = _regression_input(preprocess, records[1], [slice(None)], val)
    info = {
        "train_source": str(records[0]), "val_source": str(records[1]),
        "excluded_segment": 4, "excluded_train_indices_inclusive": [END_3 + 1, START_5 - 1],
        "train_block_lengths": lengths, "val_block_lengths": val_lengths,
        "velocity": "diff", "filter_cutoff_hz": CUTOFF_HZ, "trim_each_block_end": TRIM,
        "time_mapping": "source_time retains recorded time after resampling. time indexes regression rows only.",
    }
    with (folder / "preprocessing.json").open("x", encoding="utf-8") as stream:
        json.dump(info, stream, indent=2)
        stream.write("\n")
    print(f"识别到原版 RS 训练记录 · 排除第 4 段及两侧过渡，分段独立预处理 · 保留 {lengths} 帧",
          flush=True)
    return [train, val], ["--vel-mode", "raw", "--trim-edges", "0", "--filter-cutoff", "0"]
