"""Offline geometry for PolicyIK 13/14. The same checked paths go to the SDK stream."""
from dataclasses import dataclass

import numpy as np

from ..controllers.b601 import parking_pose
from ..trajectory.smooth import JointPath, Reference, _bounds, _controls
from .ripple import ripple_rms


def anchor(variant):
    return np.deg2rad([0., 45., 60., 0., 0., 0.]) * (1 if variant == "rs" else -1)


def _axis_amplitude(axis, shoulder, other):
    return shoulder if axis in (1, 2) else other


def _clock(t, ramp):
    """Normalized integrated quintic velocity, with an exact cruise section."""
    edge = np.minimum(t, 1.-t)
    z = np.minimum(1., edge/ramp)
    integral = ramp * z**4 * (2.5 + z*(z-3.))
    p = np.where(edge < ramp, integral, edge-.5*ramp) / (1.-ramp)
    position = np.where(t > .5, 1.-p, p)
    velocity = z**3 * (10. + z*(6.*z-15.)) / (1.-ramp)
    acceleration = np.sign(.5-t) * 30.*(z*(1.-z))**2 / (ramp*(1.-ramp))
    return position, velocity, acceleration


def _spline(planner, base, axis, amplitude, speed, direction):
    """Constant-speed pass (±1) or one sinusoidal cycle (0).

    Stretch the entire clock if required by the SDK's continuous derivative
    bounds. Preserve every signed excursion and zero acceleration at handoff.
    """
    vmax, amax, jmax = planner.limits
    cap = np.minimum(speed, vmax)
    distance = (2. if direction else 2.*np.pi) * amplitude
    ramp = np.clip(.9/max(distance / cap[axis], 1.8), .08, .45)
    # Include the exact turning points as knots and avoid near-duplicate knots.
    knots = np.linspace(0., 1., 40 if direction else 61)
    if not direction:
        for peak in (.25+.25*ramp, .75-.25*ramp):
            knots[np.argmin(abs(knots-peak))] = peak
    u, du, ddu = _clock(knots, ramp)
    q = np.tile(base, (len(knots), 1))
    vel = np.zeros_like(q)
    acc = np.zeros_like(q)
    if direction:
        q[:, axis] += direction * amplitude * (2.*u-1.)
        vel[:, axis] = direction * distance * du
        acc[:, axis] = direction * distance * ddu
    else:
        phase = 2.*np.pi*u
        q[:, axis] += amplitude * np.sin(phase)
        q[[0, -1]] = base
        vel[:, axis] = distance * np.cos(phase)*du
        acc[:, axis] = distance * (np.cos(phase)*ddu - 2.*np.pi*np.sin(phase)*du**2)
        vel[abs(np.cos(phase)) < 1.e-10] = 0.
    widths = np.diff(knots)
    controls = _controls(q, widths, vel, acc)
    low, high, peak = _bounds(controls, widths)
    if (np.any(low < planner.bounds[0]-1.e-11) or np.any(high > planner.bounds[1]+1.e-11)
            or low[axis] < base[axis]-amplitude-1.e-10 or high[axis] > base[axis]+amplitude+1.e-10):
        raise ValueError(f"J{axis+1} 标定曲线超出行程")
    duration = max(.08, 1.001 * np.max(peak[0]/cap),
                   np.sqrt(1.001*np.max(peak[1]/np.minimum(amax, 1.4))),
                   np.cbrt(1.001*np.max(peak[2]/jmax)))
    peaks = [p/duration**degree for degree, p in enumerate(peak, 1)]
    path = JointPath(controls, widths * duration, peaks, cap)
    path.check(planner.checker)
    return path


@dataclass(frozen=True)
class Sweep:
    name: str
    axis: int
    amplitude_deg: float
    speed_deg_s: float
    path: JointPath


def plan_ripple(planner, base, axis, speed):
    amp = _axis_amplitude(axis, 20., 30.)
    lo = base.copy()
    lo[axis] -= np.deg2rad(amp)
    limits = (np.minimum(planner.limits[0], np.deg2rad(30.)), *planner.limits[1:])
    approach = planner.joints(Reference.rest(base), [lo], limits=limits)
    depart = planner.joints(Reference.rest(lo), [base], limits=limits)
    passes = [Sweep(name, axis, amp, speed, _spline(planner, base, axis, np.deg2rad(amp),
                                                  np.deg2rad(speed), direction))
              for name, direction in (("forward", 1), ("reverse", -1))]
    return approach, passes, depart


def plan_tuning(planner, base, axis, variant, terms, speed, single, skip_friction, skip_gains):
    def sweep(name, amp, limit):
        path = _spline(planner, base, axis, np.deg2rad(amp), np.deg2rad(limit), 0)
        return Sweep(name, axis, amp, limit, path)

    friction, gains = [], []
    if not skip_friction:
        amp = _axis_amplitude(axis, 16., 24.)
        if ripple_rms(terms) >= .03:
            off = sweep("off", amp, 15.)
            friction.extend((off, Sweep("on", axis, amp, 15., off.path)))
        friction.append(sweep("slow", amp, 6.))
        if len(friction) == 1:
            friction.append(sweep("fast", amp, 20.))
    if not skip_gains:
        if not single and axis < 3:
            gains.append(sweep("low", 6., 8. if variant == "rs" else 6.))
        if not single and axis == 4:
            gains.append(sweep("low", 12., 12.))
            speed = 28.
        gains.append(sweep("medium", _axis_amplitude(axis, 12., 18.), speed))
    return friction, gains


def transfer(planner, start, goal, speed):
    limits = (np.minimum(planner.limits[0], np.deg2rad(speed)), *planner.limits[1:])
    return planner.joints(start, [goal], limits=limits, detour=True)


def preview_home(planner, base, variant):
    return planner.joints(Reference.rest(base), [parking_pose(variant, .01)], detour=True,
                          limits=(np.minimum(planner.limits[0], .5), *planner.limits[1:]))
