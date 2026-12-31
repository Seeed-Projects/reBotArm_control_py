"""Offline / caller-thread IK and trajectory construction for RebotArmEndPose."""
import numpy as np
import pinocchio as pin

from ..kinematics import pad_q_for_model, solve_ik
from ..kinematics.inverse_kinematics import IKParams
from .clik_tracker import IKParams as TrackingParams
from .sampler import CartesianTrajectory, TrajProfile
from .smooth import plan_joints


def _cruise(fraction, ramp):
    """Integrate a cubic velocity ramp. Keep constant-speed travel in the middle."""
    if fraction > .5:
        return 1. - _cruise(1. - fraction, ramp)
    if fraction >= ramp:
        return (fraction - ramp / 2.) / (1. - ramp)
    u = fraction / ramp
    return ramp * u**3 * (1. - .5 * u) / (1. - ramp)


def _minimum_jerk(u):
    return u**3 * (10. + u * (-15. + 6. * u))


def _preview(fraction, lead_s, duration):
    """Advance the interior phase while retaining both endpoints at rest.

    Use a minimum-jerk ramp over the first and last quarter. The maximum
    change of phase rate is 7.5 * .014 = .105, so progress stays monotone.
    Apply before CLIK, full derivative bounds and collision checks.
    """
    u = min(1., 4. * min(fraction, 1. - fraction))
    return fraction + min(.014, lead_s / duration) * _minimum_jerk(u)


class MotionPlanner:
    def __init__(self, model, frame_id, checker, limits, params):
        self.model = model
        self.frame_id = frame_id
        self.data = model.createData()
        self.checker = checker
        self.bounds = checker.low, checker.high
        self.limits = limits
        self.params = params
        self.solver = IKParams(max_iter=120, tolerance=1e-7, step_size=.85, damping=1e-7)
        self.cautious = IKParams(max_iter=200, tolerance=self.solver.tolerance, step_size=.5, damping=1e-6)
        self.reach = (sum(np.linalg.norm(x.translation) for x in model.jointPlacements[1:7])
                      + np.linalg.norm(model.frames[frame_id].placement.translation))

    def pose(self, q):
        pin.framesForwardKinematics(self.model, self.data, pad_q_for_model(self.model, q, 6))
        return self.data.oMf[self.frame_id].copy()

    def _validate_target(self, target):
        if not np.isfinite(target.homogeneous).all() or np.linalg.norm(target.translation) > self.reach + 1e-8:
            raise ValueError("Unreachable or non-finite TCP target")

    def _posture(self, q, target, position_only):
        self._validate_target(target)
        low, high = self.bounds
        center = .5 * (low + high)
        rng = np.random.default_rng(601)
        seeds = (q, .8 * q + .2 * center, center, *rng.uniform(low, high, (8, 6)))
        candidates = []
        blocked = False
        for i, seed in enumerate(seeds):
            ik = solve_ik(self.model, self.data, self.frame_id, target, seed, self.solver,
                          controlled_joints=6, position_only=position_only, max_step=.22,
                          checkpoint=self.checker.checkpoint)
            if i == 0 and not ik.success:
                # Near a wrist stop, a full Newton step can activate the
                # wrong bound. Try a gentler step on the same branch first.
                ik = solve_ik(self.model, self.data, self.frame_id, target, seed, self.cautious,
                              controlled_joints=6, position_only=position_only, max_step=.22,
                              checkpoint=self.checker.checkpoint)
            if not ik.success or not np.isfinite(ik.q).all():
                continue
            if self.checker.contact(ik.q):
                blocked = True
                continue
            delta = np.linalg.norm(ik.q - q)
            if i == 0 and delta < .65:
                return ik.q
            jac = pin.computeFrameJacobian(self.model, self.data, pad_q_for_model(self.model, ik.q, 6),
                                          self.frame_id, pin.LOCAL)[:3 if position_only else 6, :6]
            sigma = np.linalg.svd(jac, compute_uv=False)[-1]
            margin = np.minimum(ik.q - low, high - ik.q).min()
            if i == 0 and margin > .03 and sigma > .015 and np.max(np.abs(ik.q - q)) < 1.2:
                # A nearby, well-conditioned solution seeded on the active
                # branch does not need a global search over alternate branches.
                return ik.q
            score = delta + .08 * np.exp(-margin / .08) + .06 * np.exp(-sigma / .015)
            candidates.append((score, ik.q))
        if not candidates:
            if blocked:
                raise ValueError("IK solutions violate collision clearance")
            raise ValueError("IK did not converge inside joint limits")
        return min(candidates, key=lambda x: x[0])[1]

    def joints(self, start, waypoints, duration=None, *, limits=None, detour=False):
        limits = self.limits if limits is None else limits
        # Check the polynomial itself. A line between waypoints cannot detect
        # the overshoot of an in-flight retarget with nonzero derivatives.
        try:
            path = plan_joints(start, waypoints, self.bounds, limits, duration=duration)
            path.check(self.checker)
            return path
        except ValueError:
            if not detour or len(waypoints) != 1:
                raise
        # Respect the user's order for explicit waypoints. Only point-to-point
        # IK and homing requests permit an automatic joint-space detour.
        route = self.checker.route(start.q, np.asarray(waypoints[0]))
        for stop in (False, True):
            try:
                path = plan_joints(start, route[1:], self.bounds, limits, duration=duration, stop_at_knots=stop)
                path.check(self.checker)
                return path
            except ValueError:
                if stop:
                    raise

    def pose_path(self, start, target, duration, *, position_only=False):
        goal = self._posture(start.q, target, position_only)
        return self.joints(start, [goal], duration, detour=True)

    def cartesian(self, start, target, duration, *, linear, tracker, lead_s=0.):
        """Keep straight XYZ interpolation distinct from legacy SE(3) geodesics."""
        self._validate_target(target)
        if duration is not None and (not np.isfinite(duration) or duration <= 0.):
            raise ValueError("Invalid Cartesian duration")
        initial = self.pose(start.q)
        displacement = target.translation - initial.translation
        omega = pin.log3(initial.rotation.T @ target.rotation)
        distance, angle = np.linalg.norm(displacement), np.linalg.norm(omega)
        if duration is None:
            duration = max(.15, distance / .16, angle / 1.1)
        n = max(12, int(np.ceil(max(distance / .004, angle / .04, min(100., duration / self.params.dt)))))
        twist = pin.log6(initial.inverse() * target)
        ramp = .15 if self.params.profile == TrajProfile.LINEAR else self.params.accel_ratio

        def pose_at(fraction):
            # A literal linear time law steps velocity. Blend the ends of the
            # LINEAR and TRAPEZOID profiles while preserving their cruise.
            u = _preview(fraction, lead_s, duration)
            s = _minimum_jerk(u) if linear or self.params.profile == TrajProfile.MIN_JERK else _cruise(u, ramp)
            if linear:
                return pin.SE3(initial.rotation @ pin.exp3(omega * s), initial.translation + s * displacement)
            return initial * pin.exp6(twist * s)

        return self.curve(start, pose_at, n, duration, tracker=tracker)

    def curve(self, start, pose_at, n, duration, *, tracker, fractions=None):
        """Sample one continuous Cartesian path, including its two endpoints.

        pose_at takes normalized time. Optional fractions specify the normalized
        knot times to preserve during refinement and whole-curve retiming.
        """
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("Expected a positive number of sampling intervals")
        if not np.isfinite(duration) or duration <= 0.:
            raise ValueError("Invalid Cartesian duration")
        if fractions is not None:
            fractions = np.asarray(fractions, dtype=float)
            if (fractions.shape != (n + 1,) or not np.isfinite(fractions).all()
                    or fractions[0] != 0. or fractions[-1] != 1. or (np.diff(fractions) <= 0.).any()):
                raise ValueError("Expected increasing Cartesian sample fractions from 0 to 1")
        q0 = pad_q_for_model(self.model, start.q, 6)
        settings = TrackingParams(max_iter=45, tolerance=2e-10, damping=1e-9, step_size=1.)
        # Refine on geometric error, not a fixed inter-sample joint angle.
        # Near a wrist singularity a large joint change can be perfectly valid.
        for _ in range(4):
            trajectory = CartesianTrajectory()
            grid = np.linspace(0., 1., n + 1) if fractions is None else fractions
            for fraction in grid:
                trajectory.add_point(duration * fraction, pose_at(fraction))
            tracked = tracker(self.model, self.frame_id, trajectory, q0, settings,
                              null_gain=0., controlled_joints=6, checkpoint=self.checker.checkpoint)
            if len(tracked) != n + 1 or not all(p.ik_success for p in tracked):
                raise ValueError("Cartesian path contains an unsolved IK sample")
            knots = np.stack([p.q[:6] for p in tracked])
            if not np.isfinite(knots).all():
                raise ValueError("Non-finite Cartesian IK")
            path = plan_joints(start, knots[1:], self.bounds, self.limits, duration=duration, sampled=True,
                               sample_widths=None if fractions is None else np.diff(fractions))
            for t in path.times[:-1] + .5 * path.widths:
                if self.checker.checkpoint is not None:
                    self.checker.checkpoint()
                pose = self.pose(path.sample(t).q)
                desired = pose_at(t / path.duration)
                if (np.linalg.norm(pose.translation - desired.translation) > .0003 or
                        np.linalg.norm(pin.log3(desired.rotation.T @ pose.rotation)) > .001):
                    break
            else:
                path.check(self.checker)
                return path
            if fractions is not None:
                fractions = np.interp(np.arange(2*n + 1) / 2., np.arange(n + 1), fractions)
            n *= 2
        raise ValueError("No continuous IK path following the requested Cartesian poses")
