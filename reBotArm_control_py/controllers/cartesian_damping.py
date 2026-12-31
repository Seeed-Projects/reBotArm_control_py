"""Cartesian damping in base-aligned axes about the tool origin."""

import numpy as np
import pinocchio as pin


def compute_cartesian_damping_torque(model, data, frame_id, q, qd, gains, torque_limit):
    """Return the damping torque for the leading arm joints represented by qd."""
    jacobian = pin.computeFrameJacobian(
        model, data, q, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
    )[:, : qd.size]
    twist = jacobian @ qd
    return damping_torque_from_twist(jacobian, twist, gains, torque_limit)


def damping_torque_from_twist(jacobian, twist, gains, torque_limit):
    """Map a base-aligned tool twist to bounded opposing joint torques."""
    return _bounded_joint_torque(jacobian.T @ -(gains * twist), torque_limit)


def effective_mass_damping(model, data, q, jacobian, stiffness, ratio, gain_caps, *, z_mobility=None):
    """Directional damping with non-arm joints locked.

    Optionally fill a three-element output with the Z row of J_xyz M⁻¹ J_xyzᵀ.
    It maps a base-frame force to the vertical acceleration it induces at this pose.
    """
    n = jacobian.shape[1]
    mass = pin.crba(model, data, q)[:n, :n]
    # CRBA supplies the upper triangle. Each squared column norm below is
    # the acceleration along an axis due to a unit wrench along that axis.
    mass = np.triu(mass) + np.triu(mass, 1).T
    try:
        projected = np.linalg.solve(np.linalg.cholesky(mass), jacobian.T)
    except np.linalg.LinAlgError as exc:
        raise ValueError("关节质量矩阵非正定") from exc
    mobility = np.linalg.norm(projected, axis=0)
    if not np.all(np.isfinite(mobility)):
        raise ValueError("末端等效质量计算异常")
    if z_mobility is not None:
        # Reuse the same Cholesky solve, including its off-diagonal products.
        z_mobility[:] = projected[:, 2] @ projected[:, :3]
    # norm = 1 / sqrt(m_eff). At zero mobility use the cap for a sprung
    # axis, and zero for an axis with no spring.
    gains = np.where(stiffness > 0., gain_caps, 0.)
    np.divide(2. * ratio * np.sqrt(stiffness), mobility, out=gains, where=mobility > 0.)
    return np.minimum(gains, gain_caps)


def cartesian_impedance_torque(jacobian, current, reference, twist, stiffness, damping, torque_limit):
    """Spring and damper about the tool origin, expressed in base-aligned axes.

    The reference is stationary. Translation gains are N/m, rotation gains
    N·m/rad. Both wrench terms share a single joint torque limit.
    """
    error = cartesian_pose_error(current, reference)
    return impedance_torque_from_error(jacobian, error, twist, stiffness, damping, torque_limit)


def cartesian_pose_error(current, reference):
    """Tool displacement toward the reference, in base-aligned axes (m, rad)."""
    return np.concatenate((reference.translation - current.translation,
                           pin.log3(reference.rotation @ current.rotation.T)))


def impedance_torque_from_error(jacobian, error, twist, stiffness, damping, torque_limit, *,
                                joint_torque=None, prioritize_orientation=False, priority_z_damping=0.):
    """Map the total wrench once. Optional priority only affects saturated tasks."""
    wrench = stiffness * error - damping * twist
    if not np.all(np.isfinite(wrench)):
        raise RuntimeError("Non-finite Cartesian impedance wrench")
    tau = jacobian.T @ wrench
    if joint_torque is not None:
        tau += joint_torque
    if not np.all(np.isfinite(tau)):
        raise RuntimeError("Non-finite combined impedance torque")
    if prioritize_orientation and np.max(np.abs(tau)) > torque_limit:
        # Retain a bounded part of the rotational correction. Move from that
        # allocation toward the full request until the first joint hits its cap.
        anchor = _bounded_joint_torque(jacobian[3:].T @ wrench[3:], .5 * torque_limit)
        if priority_z_damping > 0. and twist[2] * wrench[2] < 0.:
            # The Z damper is already in the total wrench. Reserve only its
            # share of net braking, never an opposing spring or a second force.
            brake = min(priority_z_damping, damping[2]) * abs(twist[2])
            force = np.clip(wrench[2], -brake, brake)
            anchor += _bounded_joint_torque(jacobian[2] * force, .25 * torque_limit)
        remaining = tau - anchor
        scale = np.max(np.abs(remaining) / (torque_limit - np.sign(remaining) * anchor))
        return anchor + remaining / scale
    return _bounded_joint_torque(tau, torque_limit)


def _bounded_joint_torque(tau, torque_limit):
    peak = np.max(np.abs(tau))
    if not np.isfinite(peak):
        return np.zeros_like(tau)
    if peak > torque_limit:
        # Scale every joint equally to preserve the torque direction.
        tau *= torque_limit / peak
    return tau
