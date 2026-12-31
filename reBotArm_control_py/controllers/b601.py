"""B601 hardware/model checks shared by the two MIT gravity users."""
import numpy as np

from ..trajectory.smooth import rest_times


class StopBlend:
    """Gradually engage position control if a stop clipped the first encoder reading.

    Leave gravity, damping and unaffected axes alone. The same minimum jerk
    law as the motion planner sets the time scale from the measured offset.
    """
    def __init__(self, measured, command, limits):
        self._times = rest_times(np.abs(measured - command), limits)
        self._axes = self._times > 0.
        self._end = float(np.max(self._times))
        self._time = 0.

    def apply(self, values, dt, *, speed=False):
        if self._time >= self._end:
            return values
        # A POS_VEL packet needs positive speed. Use the interval midpoint.
        t = self._time + (.5 * dt if speed else 0.)
        self._time += dt
        u = np.minimum(1., t / self._times[self._axes])
        result = values.copy()
        result[self._axes] *= np.minimum(1., u**3 * (10. + u * (-15. + 6. * u)))
        return result


def validate_profile(group, frame, variant):
    vendor, tcp = {"rs": ("robstride", "gripper_end"), "dm": ("damiao", "end_link")}[variant]
    if frame != tcp:
        raise ValueError(f"{variant.upper()} requires TCP {tcp}")
    joints = getattr(group, "_jcfgs", None)
    if joints is not None:
        if any(j.vendor != vendor for j in joints) or len({j.motor_id for j in joints}) != 6:
            raise ValueError(f"Expected six distinct {vendor} motors in the B601 arm group")
        if vendor == "damiao" and len({j.feedback_id for j in joints}) != 6:
            raise ValueError("Expected six distinct DM feedback IDs")


def feedback_bounds(model, variant):
    """Encoder acceptance only. Never use these for motion commands."""
    # Same allowance for readings at a stop as the SDK's hand guidance.
    # At the fold use the documented, arm-specific PolicyIK zero offsets.
    tolerance = np.deg2rad(.2)
    low = model.lowerPositionLimit[:6] - tolerance
    high = model.upperPositionLimit[:6] + tolerance
    if variant == "rs":
        low[1:3] = -np.deg2rad([.2, 2.])
    else:
        high[1:3] = np.deg2rad([2., 3.])
    return low, high


def parking_pose(variant, tolerance):
    """Leave J2/J3 room to settle at the fold while staying inside zero tolerance."""
    pose = np.zeros(6)
    inset = min(.005, .5 * tolerance)
    pose[1:3] = inset if variant == "rs" else -inset
    return pose
