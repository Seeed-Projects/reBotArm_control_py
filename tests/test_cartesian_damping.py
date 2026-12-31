"""Test Cartesian damping through the control callback without motor I/O."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pinocchio as pin

from reBotArm_control_py.actuator import RebotArm
from reBotArm_control_py.controllers import RebotArmEndPose


class CartesianDampingTests(TestCase):
    def test_callback_matches_tool_twist_and_preserves_damping_when_limited(self):
        gains = np.array([6., 2., 8., .3, .5, .7])
        limit = .05
        qd = np.array([.1, -.2, .3, -.4, .2, .5])
        q = np.array([.2, .4, .6, -.2, .3, .1])
        for hw_yaml in ("rebotarm_rs.yaml", "rebotarm_dm.yaml"):
            with self.subTest(hw_yaml=hw_yaml):
                arm = RebotArm(hw_yaml)
                controller = RebotArmEndPose(
                    arm, arm_control_mode="mit", cartesian_damping=gains,
                    cartesian_damping_torque_limit=limit,
                )
                model = controller._model
                data = model.createData()
                model_q = np.r_[q, 0., 0.]
                model_qd = np.r_[qd, 0., 0.]
                pin.forwardKinematics(model, data, model_q, model_qd)
                frame = model.getFrameId(arm.end_effector_frame)
                ref = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
                twist = pin.getFrameVelocity(model, data, frame, ref).vector
                gravity = pin.computeGeneralizedGravity(model, data, model_q)[:6]

                with patch.object(arm.arm, "get_feedback_positions", side_effect=[q - qd * .01, q]), \
                        patch.object(arm.arm, "send_mit") as send, \
                        patch.object(arm.gripper, "send_mit"), \
                        patch("reBotArm_control_py.controllers.rebotarm_endpose_controller.time.monotonic",
                              side_effect=[1., 1.01]):
                    controller._loop_cb(arm, .01)
                    controller._loop_cb(arm, .01)

                torque = send.call_args.kwargs["tau"] - gravity
                jacobian = pin.computeFrameJacobian(model, data, model_q, frame, ref)[:, :6]
                expected = -jacobian.T @ (gains * twist)
                expected *= min(1., limit / np.max(np.abs(expected)))
                np.testing.assert_allclose(torque, expected, atol=1e-12)
                self.assertLess(torque @ qd, 0.)
                self.assertAlmostEqual(np.max(np.abs(torque)), limit)

    def test_missing_positions_reset_the_velocity_estimate(self):
        arm = RebotArm("rebotarm_rs.yaml")
        controller = RebotArmEndPose(
            arm, use_gravity_ff=False, cartesian_damping=[1.] * 6,
            cartesian_damping_torque_limit=1.,
        )
        q = np.zeros(6)
        samples = [q, None, q + .01, q + .02, q + .02]
        with patch.object(arm.arm, "get_feedback_positions", side_effect=samples), \
                patch.object(arm.arm, "send_mit") as send, \
                patch.object(arm.gripper, "send_mit"), \
                patch("reBotArm_control_py.controllers.rebotarm_endpose_controller.time.monotonic",
                      side_effect=[1., 1.02, 1.03, 1.04]):
            for _ in samples:
                controller._loop_cb(arm, .01)
        torques = [call.kwargs["tau"] for call in send.call_args_list]
        np.testing.assert_array_equal(np.stack(torques[:3]), np.zeros((3, 6)))
        self.assertGreater(np.linalg.norm(torques[3]), 0.)
        np.testing.assert_array_equal(torques[4], q)

    def test_invalid_configuration_is_rejected(self):
        arm = RebotArm("rebotarm_rs.yaml")
        with self.assertRaisesRegex(ValueError, "MIT mode"):
            RebotArmEndPose(arm, arm_control_mode="posvel", cartesian_damping=[1.] * 6)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            RebotArmEndPose(arm, cartesian_damping=[-1.] * 6)
        with self.assertRaisesRegex(ValueError, "torque limit"):
            RebotArmEndPose(arm, cartesian_damping=[1.] * 6)


def test_impedance_uses_base_axes_and_limits_combined_spring_and_damper():
    from reBotArm_control_py.controllers.cartesian_damping import cartesian_impedance_torque

    current = pin.SE3(pin.exp3(np.array([0., 0., np.pi / 2])), np.array([.2, 0., .1]))
    reference = pin.SE3(pin.exp3(np.array([.1, 0., 0.])) @ current.rotation,
                        current.translation + [.01, -.03, 0.])
    stiffness = np.array([30., 20., 10., 2., 3., 4.])
    twist = np.array([.05, 0., 0., -.1, 0., 0.])
    expected = np.array([.25, -.6, 0., .3, 0., 0.])
    for limit in (1., .15):
        tau = cartesian_impedance_torque(np.eye(6), current, reference, twist, stiffness, np.ones(6), limit)
        np.testing.assert_allclose(tau, expected * min(1., limit / .6), atol=1e-12)


def test_joint_and_cartesian_impedance_share_limit_after_addition():
    from reBotArm_control_py.controllers.cartesian_damping import impedance_torque_from_error

    error = np.array([.7, .3, 0., 0., 0., 0.])
    joint_tau = np.array([-.5, .5, 0., 0., 0., 0.])
    tau = impedance_torque_from_error(np.eye(6), error, np.zeros(6), np.ones(6),
                                      np.ones(6), .4, joint_torque=joint_tau)
    np.testing.assert_allclose(tau, [.1, .4, 0., 0., 0., 0.])


def test_directional_effective_mass_handles_coupling_and_singular_tool_axes():
    from reBotArm_control_py.controllers.cartesian_damping import effective_mass_damping

    mass = np.diag(np.arange(1., 9.))
    mass[0, 1] = mass[1, 0] = .5
    jac = np.eye(6)
    jac[0, 1] = .4
    jac[2] = 0.
    stiffness = np.array([45., 45., 45., 0., 2., 2.])
    caps = np.array([50., 16., 16., 1., 1., 1.])
    z_row = np.full(3, np.nan)
    with patch.object(pin, "crba", return_value=np.triu(mass)):
        gains = effective_mass_damping(None, None, None, jac, stiffness, .7, caps, z_mobility=z_row)
    np.testing.assert_array_equal(z_row, 0.)
    mobility = np.diag(jac @ np.linalg.inv(mass[:6, :6]) @ jac.T)
    expected = caps.copy()
    moving = mobility > 0
    expected[moving] = np.minimum(caps[moving], 1.4 * np.sqrt(stiffness[moving] / mobility[moving]))
    np.testing.assert_allclose(gains, expected)


def test_vertical_mobility_uses_the_same_locked_finger_inertia_and_signed_cross_terms():
    from reBotArm_control_py.controllers.cartesian_damping import effective_mass_damping

    mass = np.diag(np.arange(1., 9.))
    mass[0, 2] = mass[2, 0] = .4
    mass[1, 6] = mass[6, 1] = .8
    jac = np.eye(6)
    jac[2, 1] = .6
    z_row = np.empty(3)
    with patch.object(pin, "crba", return_value=np.triu(mass)) as inertia:
        effective_mass_damping(None, None, None, jac, np.ones(6), .8, np.ones(6), z_mobility=z_row)
    inertia.assert_called_once()
    expected = jac[:3] @ np.linalg.solve(mass[:6, :6], jac[:3].T)
    np.testing.assert_allclose(z_row, expected[2])
    assert z_row[0] < 0. < z_row[1]


def test_saturated_impedance_preserves_net_z_braking_without_counting_it_twice():
    from reBotArm_control_py.controllers.cartesian_damping import impedance_torque_from_error

    def command(x, z, priority):
        error = np.array([x, 0., z, 0., .2, 0.])
        twist = np.array([0., 0., .4, 0., 0., 0.])
        return impedance_torque_from_error(np.eye(6), error, twist, np.ones(6), np.ones(6), 1.,
                                           prioritize_orientation=True, priority_z_damping=priority)

    np.testing.assert_allclose(command(.5, 0., 1.), command(.5, 0., 0.))
    np.testing.assert_allclose(command(4., 0., 0.), [1., 0., -.10, 0., .2, 0.])
    # A quarter of the budget remains dedicated to braking. The remaining
    # -.15 shares the same 1/4 scale as the large horizontal request.
    np.testing.assert_allclose(command(4., 0., 1.), [1., 0., -.2875, 0., .2, 0.])
    np.testing.assert_allclose(command(4., .3, 1.), [1., 0., -.10, 0., .2, 0.])
    np.testing.assert_allclose(command(4., .8, 1.), command(4., .8, 0.))


def test_orientation_allocation_only_changes_saturated_commands():
    from reBotArm_control_py.controllers.cartesian_damping import impedance_torque_from_error

    for sign in (-1, 1):
        error = sign * np.array([.8, 0., 0., 0., .2, 0.])
        for limit, expected in ((.4, [.4, 0., 0., 0., .2, 0.]), (1., [.8, 0., 0., 0., .2, 0.])):
            result = impedance_torque_from_error(np.eye(6), error, np.zeros(6), np.ones(6),
                                                 np.ones(6), limit, prioritize_orientation=True)
            np.testing.assert_allclose(result, sign * np.array(expected))
