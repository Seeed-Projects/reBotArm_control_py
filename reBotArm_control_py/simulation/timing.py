"""Measure Linux scheduling separately from deterministic trajectory comparisons."""
import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import threading
import time

import numpy as np

from ..actuator import RebotArm
from ..controllers import RebotArmEndPose
from .plant import SimulatedArm
from .scenarios import cases, poses, submit


def _stats(values):
    ms = 1000. * np.array(values, dtype=float)
    return dict(mean_ms=float(ms.mean()), std_ms=float(ms.std()), min_ms=float(ms.min()),
                p95_ms=float(np.quantile(ms, .95)), p99_ms=float(np.quantile(ms, .99)),
                max_ms=float(ms.max()))


def _handoff(controller):
    """Inspect the accepted segment without injecting any servo commands."""
    with controller._changed:
        stream = controller._stream
        if stream.pending is not None:
            phase, path = stream.pending
            remaining = phase - stream.phase
        else:
            path, remaining = stream.path, 0.
        reference = stream.ref
    start = path.sample(0.) if path is not None else reference
    speed = float(np.max(np.abs(start.v)))
    return dict(remaining_phase_ms=1000. * remaining, start_speed_rad_s=speed,
                start_acceleration_rad_s2=float(np.max(np.abs(start.a))),
                joined_in_motion=bool(speed > 1.e-9))


class _Clock:
    """Run the SDK's actual deadline loop without creating a hardware transport."""
    temperature_stop_reason = None

    def __init__(self, sim, ticks):
        self.sim = sim
        self._ctrl_rate = sim.rate
        self._running = True
        self.control_loop_error = None
        self.samples = np.empty((ticks, 3))
        self.count = 0
        self.ticks = ticks
        self.ready = threading.Event()

    def _ctrl_fn(self, _, dt):
        before = time.perf_counter()
        self.ready.set()
        self.sim.callback(self.sim, dt)
        sent = time.perf_counter()
        if self.sim.control_loop_active:
            self.sim.advance()
        self.samples[self.count] = dt, sent - before, time.perf_counter() - before
        self.count += 1
        self._running = self.sim.control_loop_active and self.count < self.ticks

    def disable_all(self):
        self.sim.disable_all()


def measure(variant, mode, directory, seconds=7., *, rate_hz=None):
    case = next(c for c in cases(variant) if c.name == "retarget")
    options = case.options if rate_hz is None else replace(
        case.options, rate_hz=rate_hz, delay_steps=round(.004 * rate_hz))
    sim = SimulatedArm(variant, case.start, options=options)
    targets = poses(sim, case)[1]
    controller = RebotArmEndPose(sim, arm_control_mode=mode)
    controller.start()
    clock = _Clock(sim, int(seconds * sim.rate))
    # The receiver has no device API. It supplies only the scheduler's
    # clock, callback and in-memory failure handling.
    thread = threading.Thread(target=RebotArm._control_loop_impl, args=(clock,), daemon=True)
    planning, handoffs = [], []
    try:
        if not submit(controller, case, targets):
            raise RuntimeError(controller.last_error)
        thread.start()
        if not clock.ready.wait(2.):
            raise TimeoutError("The offline clock did not start")
        t0 = time.perf_counter()
        for index, at in enumerate(case.events[1:], 1):
            time.sleep(max(0., t0 + at - time.perf_counter()))
            before = time.perf_counter()
            if not submit(controller, case, targets, index):
                raise RuntimeError(controller.last_error)
            planning.append(1000 * (time.perf_counter() - before))
            handoffs.append(_handoff(controller))
        thread.join(seconds + 5.)
        if thread.is_alive() or clock.control_loop_error or controller.last_error:
            raise RuntimeError(clock.control_loop_error or controller.last_error or "Clock did not finish")
        if clock.count != clock.ticks or sim.writes != clock.ticks or not controller.wait_until_idle(0):
            raise RuntimeError("Incomplete servo run or no measured arrival")
    finally:
        clock._running = False
        if thread.is_alive():
            thread.join()
        controller.end(home=False)
    # The first dt is initialized to the requested period.
    dt, callback, total = clock.samples[1:].T
    name = f"{variant}-{mode}"
    with (directory / f"{name}_clock.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["period_s", "callback_s", "including_physics_s"])
        writer.writerows(clock.samples[1:])
    return dict(intervals=len(dt), packets=sim.writes, planned_rate_hz=sim.rate,
                effective_rate_hz=float(1. / dt.mean()), period=_stats(dt), callback=_stats(callback),
                callback_and_physics=_stats(total), over_1_5_periods=int(np.sum(dt > 1.5 * sim.dt)),
                over_2_periods=int(np.sum(dt > 2 * sim.dt)), planning_ms=planning, handoffs=handoffs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/b601"))
    parser.add_argument("--rate", type=float, help="Simulated servo frequency (default from hardware YAML)")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    results = {}
    for profile in ("rs-mit", "dm-mit", "dm-posvel"):
        results[profile] = measure(*profile.split("-"), args.out, rate_hz=args.rate)
        print(profile, results[profile]["period"], flush=True)
        (args.out / "timing.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
