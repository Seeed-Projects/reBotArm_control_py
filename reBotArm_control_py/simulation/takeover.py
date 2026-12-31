"""Compare stop takeover on simulated drives with a displaced encoder zero."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..controllers import RebotArmEndPose
from ..controllers.b601 import StopBlend
from .plant import SimulatedArm
from .scenarios import cases


def trial(arm, mode, axis, offset, *, blend):
    """Change only the engagement of the initial packet, leaving gravity and damping intact."""
    case = cases(arm)[1]
    q = case.start.copy()
    if axis == 2:
        # Fold with enough space for the fingers and wrist in each model.
        q = np.array([.15, .45, 0., .68366482, -1.07352265, -.19984732]) if arm == "rs" else np.zeros(6)
    q[axis] = 0.
    bias = np.zeros(6)
    bias[axis] = offset * (-1 if arm == "rs" else 1)
    sim = SimulatedArm(arm, q, options=replace(case.options, encoder_bias_rad=bias))
    ctrl = RebotArmEndPose(sim, arm_control_mode=mode)
    nominal = sim.applied[axis]
    states = []
    ctrl.start()
    try:
        if not blend:
            # In-memory ablation. Keep the exact same clipped command and
            # simulated feedback but engage all position gains from tick 1.
            ctrl._start_blend = StopBlend(q, q, ctrl._limits)
        for _ in range(round(1.4 * sim.rate)):
            sim.step()
            if not sim.control_loop_active:
                raise RuntimeError(ctrl.last_error)
            states.append((sim.data.qpos[axis], sim.data.qvel[axis], sim.applied[axis] - nominal))
    finally:
        ctrl.end(home=False)
    angle, speed, tau = np.asarray(states).T
    return dict(profile=f"{arm}-{mode}", joint=axis + 1, encoder_bias_rad=bias[axis], blend=blend,
                first_delta_tau_nm=abs(tau[0]), peak_delta_tau_nm=max(abs(tau)),
                peak_speed_rad_s=max(abs(speed)), peak_acceleration_rad_s2=max(abs(np.diff(speed, prepend=0.))) / sim.dt,
                final_mechanical_rad=angle[-1], final_encoder_rad=angle[-1] + bias[axis])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/b601/takeover.csv"))
    args = parser.parse_args()
    rows = []
    for arm, mode in (("rs", "mit"), ("dm", "mit"), ("dm", "posvel")):
        large = 2 if arm == "rs" else 1
        for axis, offset in ((1, .002), (2, .002), (large, .015), (large, .03)):
            for blend in (False, True):
                rows.append(trial(arm, mode, axis, offset, blend=blend))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(args.out)


if __name__ == "__main__":
    main()
