"""Exercise the RS example with simulated CAN replies and a deterministic clock."""
import csv
import json
import signal
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory
from threading import Event

import numpy as np

from reBotArm_control_py.actuator import RebotArm
from reBotArm_control_py.controllers import RebotArmEndPose

from example import rs_hand_guidance as ab
from example.rs_guidance_stream import GuideEstimate, GuideSample, RSImpedanceReturn


class ExampleStartupTests(TestCase):
    def setUp(self):
        cfg = ab.load_cfg("rebotarm_rs.yaml")
        joints = cfg["joints"][:6]
        model = ab.load_robot_model(cfg["urdf_path"])
        self.now = 0.
        self.initial = np.array([.1, .6, 1., -.2, .3, .1])
        self.q = self.initial.copy()
        self.args = SimpleNamespace(stiffness=None, joint_impedance=False, channel=None,
                                    gains=ab.DEFAULT_GAINS, damping_mode="fixed",
                                    damping_ratio=ab.DEFAULT_DAMPING_RATIO,
                                    torque_limit=.25, preflight=False, start_on=True)
        self.motors = [Mock() for _ in joints]
        for i, motor in enumerate(self.motors):
            motor.robstride_get_param_f32_host_id.side_effect = lambda *args, i=i: self.q[i]
            motor.robstride_get_param_i8.return_value = 0
            motor.robstride_get_fault_report.return_value = (0, 0)
            motor.get_state_snapshot.return_value = SimpleNamespace(
                feedback_age_s=.001, feedback_sequence=7,
                state=SimpleNamespace(arbitration_id=0, status_code=2, torq=float(i), t_mos=30., pos=self.q[i]))
            motor.send_mit.side_effect = lambda pos, vel, kp, kd, tau, i=i: self.follow(i, pos, kp)
        bus = self.bus = Mock()
        self.stream_positions = {}
        self.poll_times = []
        self.write_indices = []
        bus.poll_feedback_once.side_effect = self.publish_frame
        by_id = {joint.motor_id: motor for joint, motor in zip(joints, self.motors)}
        bus.add_robstride_motor.side_effect = lambda motor_id, host_id, model: by_id[motor_id]
        self.enter_patch(ab, "Controller", Mock(return_value=bus))
        self.enter_patch(ab, "time", SimpleNamespace(monotonic=lambda: self.now, sleep=self.sleep))
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.csv = Path(folder.name) / "trial.csv"
        self.enter_patch(ab, "LOCAL_RS_URDF", self.csv.with_name("default.urdf"))
        self.enter_patch(ab.b601_interactive, "RS_DEFAULT", self.csv.with_name("interactive.yaml"))
        self.run_args = (self.args, cfg, model, model.getFrameId(cfg["end_effector_frame"]), joints, self.csv)

    def enter_patch(self, module, name, value):
        ctx = patch.object(module, name, value)
        ctx.start()
        self.addCleanup(ctx.stop)

    def follow(self, joint, position, kp):
        if kp:
            self.q[joint] = position
            self.motors[joint].get_state_snapshot.return_value.state.pos = position

    def publish_frame(self):
        """Only a controller poll publishes new status. Re-reading a snapshot is a cache hit."""
        self.poll_times.append(self.now)
        self.write_indices.append(self.motors[0].send_mit.call_count)
        for i, motor in enumerate(self.motors):
            snap = motor.get_state_snapshot.return_value
            snap.feedback_sequence += 1
            snap.state.pos = self.stream_positions[i]() if i in self.stream_positions else self.q[i]

    def drag_torques(self, count):
        # Select the first MIT batch after each drag update, excluding the q sample.
        indices = self.write_indices[-count-1:-1]
        return np.array([[m.send_mit.call_args_list[i].args[-1] for m in self.motors] for i in indices])

    def sleep(self, dt):
        self.now += dt

    def open_stream_fixture(self):
        model, joints = self.run_args[2], self.run_args[4]
        stream = ab.RSGuideStream(self.motors, joints, self.bus, clock=ab.time,
                                  check_status=ab.check_motor_status, max_age=ab.MAX_SAMPLE_SECONDS)
        initial = [m.get_state_snapshot() for m in self.motors]
        stream.start(ab.DragPositionCheck(model, self.q.copy(), self.now), initial)
        self.zero = np.zeros(6)
        stream.send(self.zero, self.zero, ab.BASE_KD, self.zero)
        return stream

    def test_stream_uses_each_encoders_timestamp_and_repeats_the_last_torque(self):
        stream = self.open_stream_fixture()
        a, b = [m.get_state_snapshot.return_value for m in self.motors[:2]]
        b.feedback_age_s = .002
        first = stream.next_feedback()
        self.assertAlmostEqual(first.stamp, .008)
        np.testing.assert_allclose(first.axis_stamps, [.009, .008, .009, .009, .009, .009])
        stream.send(self.zero, self.zero, ab.BASE_KD, np.ones(6))
        self.q[:2] += [.008, .011]
        a.feedback_age_s, b.feedback_age_s = .003, .001
        second = stream.next_feedback()
        self.assertAlmostEqual(second.stamp, .017)
        np.testing.assert_allclose(second.axis_stamps, [.017, .019, .019, .019, .019, .019])
        self.assertAlmostEqual(first.axis_stamps[0], .009)
        np.testing.assert_allclose(second.velocity, [1., 1., 0., 0., 0., 0.])
        for motor in self.motors:
            self.assertEqual([cmd.args[-1] for cmd in motor.send_mit.call_args_list], [0., 0., 0., 1., 1., 1.])
            motor.robstride_get_param_f32_host_id.assert_not_called()

    def test_one_frozen_sequence_cannot_refresh_the_batch_or_extend_its_deadline(self):
        stream = self.open_stream_fixture()

        def frozen_wrist():
            self.publish_frame()
            snap = self.motors[-1].get_state_snapshot.return_value
            snap.feedback_sequence = 7
            snap.feedback_age_s = 0.

        self.bus.poll_feedback_once.side_effect = frozen_wrist
        with self.assertRaisesRegex(RuntimeError, "反馈已过期"):
            stream.next_feedback()
        self.assertLessEqual(self.now, ab.MAX_SAMPLE_SECONDS + .0041)
        self.assertGreater(stream.report()["cached_batches"], 1)
        self.assertEqual(stream.report()["phases"]["startup"]["feedback"]["count"], 0)

    def test_stream_does_not_replay_missed_slots_or_count_a_partial_send(self):
        stream = self.open_stream_fixture()
        self.sleep(.037)
        stream.next_feedback()
        stream.send(self.zero, self.zero, ab.BASE_KD, self.zero)
        self.assertEqual(self.motors[0].send_mit.call_count, 2)
        stream.next_feedback()
        np.testing.assert_allclose(self.poll_times, [.037, .040])
        self.motors[3].send_mit.side_effect = RuntimeError("write failed")
        with self.assertRaisesRegex(RuntimeError, "write failed"):
            stream.send(self.zero, self.zero, ab.BASE_KD, self.zero)
        self.assertEqual(stream.report()["phases"]["startup"]["send"]["count"], 3)
        self.assertEqual(self.motors[5].send_mit.call_count, 3)

    def test_stream_rejects_a_backwards_sequence(self):
        stream = self.open_stream_fixture()
        self.motors[2].get_state_snapshot.return_value.feedback_sequence = 5
        with self.assertRaisesRegex(RuntimeError, "joint3.*序号"):
            stream.next_feedback()

    def test_preflight_only_reads(self):
        self.args.preflight = True
        ab.run(*self.run_args)
        self.bus.poll_feedback_once.assert_not_called()
        for motor in self.motors:
            motor.robstride_set_active_report.assert_not_called()
            motor.ensure_mode.assert_not_called()
            motor.enable.assert_not_called()
            motor.send_mit.assert_not_called()
            motor.disable.assert_not_called()
        self.assertFalse(self.csv.exists())

    def check_rs_stream(self):
        counts = []
        updates = []

        def operator():
            counts.append(feedforward.call_count)
            updates.append(self.now)
            return "q" if len(counts) == 101 else None

        with patch.object(ab, "checked_feedforward", wraps=ab.checked_feedforward) as feedforward, \
                patch.object(ab, "read_drag_command", side_effect=operator):
            ab.run(*self.run_args)
        np.testing.assert_array_equal(np.diff(counts), 1)
        np.testing.assert_allclose(np.diff(updates), .01, atol=1.e-9)
        result = json.loads(self.csv.with_suffix(".home.json").read_text())
        self.assertTrue(result["home_confirmed"])
        stats = result["stream"]
        self.assertEqual((stats["target_send_hz"], stats["target_feedback_hz"]), (250., 100.))
        for phase in ("startup", "drag", "home"):
            values = stats["phases"][phase]
            self.assertAlmostEqual(values["send"]["mean_hz"], 250.)
            self.assertAlmostEqual(values["feedback"]["mean_hz"], 100.)
        drag = stats["phases"]["drag"]
        self.assertEqual(drag["gravity"]["count"], 100)
        self.assertAlmostEqual(drag["gravity"]["mean_hz"], 100.)
        self.assertAlmostEqual(drag["send"]["max_gap_ms"], 4.)
        self.assertEqual(stats["rechecks"], 0)
        for motor in self.motors:
            # One register sweep on either side of enable. Everything from
            # the ramp through the final HOME check comes from status frames.
            self.assertEqual(motor.robstride_get_param_f32_host_id.call_count, 2)
            self.assertEqual(motor.send_mit.call_count, 2 + sum(
                phase["send"]["count"] for phase in stats["phases"].values()))
            motor.disable.assert_called_once()

    def test_damping_stream_rates_and_no_register_polling(self):
        self.check_rs_stream()

    def guide_compensation(self, *, tuned_impedance):
        joints = self.run_args[4]
        profile = ab.MITProfile(
            arm="rs", rate_hz=250., urdf_sha256="fixture", models=tuple(j.model for j in joints),
            kp=(100.,)*6, kd=(5.,)*6, friction_scale=(.5,)*6,
            ripple_scale=((1., .5), 0., 0., 0., 0., 0.), ripple_lead_s=(.005,)*6)
        dynamics = SimpleNamespace(
            ripple_terms=(((126., .20, 0.), (252., .04, 0.)),) + ((),)*5,
            fc=np.full(6, .12), fv=np.zeros(6), friction=lambda v: .12 * np.tanh(v / .05))
        return ab.RSGuideCompensation(dynamics, profile, tuned_impedance=tuned_impedance)

    def test_damping_cogging_ramp_original_task_priority_and_off(self):
        compensation = self.guide_compensation(tuned_impedance=False)
        self.assertIsNone(compensation.rebound)
        for t, expected in ((0., 0.), (.05, .11), (.10, .20)):
            frame = GuideSample(np.zeros(6), t, np.zeros(6), [], np.full(6, t))
            task = np.full(6, .05)
            compensation.apply(compensation.estimate(frame, t, .05, []), task, .25)
            self.assertAlmostEqual(compensation.ripple[0], expected)
            self.assertAlmostEqual(task[0], .05 + expected)
            np.testing.assert_array_equal(task[1:], .05)
            np.testing.assert_array_equal(compensation.friction, 0.)
        compensation.off()
        np.testing.assert_array_equal(compensation.ripple, 0.)
        self.assertAlmostEqual(compensation.report()["peak_ripple_nm"][0], .20)

    def test_friction_only_assists_return_and_ignores_a_single_encoder_count(self):
        compensation = self.guide_compensation(tuned_impedance=True)
        spring = np.array([1., 1., -1., 1., 1., 0.])
        task = np.array([.4, .4, -.4, -.4, .4, .4])
        for i in range(12):
            t = .01 * i
            q = np.full(6, (i % 2) * 2*np.pi/16384)
            frame = GuideSample(q, t, np.full(6, .04 if i % 2 else -.04), [], np.full(6, t))
            compensation.apply(compensation.estimate(frame, t, .01, [0]), task.copy(), 1.5, spring=spring)
            np.testing.assert_array_equal(compensation.friction, 0.)
        for t, speed in ((.12, .2), (.13, 0.), (.14, -.2)):
            frame = GuideSample(np.full(6, .002), t, np.full(6, speed), [], np.full(6, t))
            compensation.apply(compensation.estimate(frame, t, .01, [0]), task.copy(), 1.5, spring=spring)
            self.assertEqual(compensation.ripple[0], 0.)
            if speed > 0.:
                f = compensation.friction[1]
                self.assertGreater(f, 0.)
                self.assertLessEqual(f, .5 * .12)
                np.testing.assert_array_equal(compensation.friction, [0., f, 0., 0., f, 0.])
            else:
                np.testing.assert_array_equal(compensation.friction, 0.)

    def test_return_damping_survives_crossing_without_changing_fixed_or_rotation_gains(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        tuning = ab.initial_tuning(self.args)
        gains = np.array([8., 15., 4., .2, .3, .4])
        response = self.guide_compensation(tuned_impedance=True).rebound
        velocity = np.array([.4, -.4, .3, 0., 0., 0.])
        joints = np.array([3., -1., 0., 0., 3., 0.])
        near = response.update(tuning, gains, velocity, velocity, joints, joints, 1., mass=True)
        self.assertTrue(np.all(near[:3] > gains[:3]))
        self.assertTrue(np.all(near <= 2. * tuning.gains))
        np.testing.assert_array_equal(near[3:], gains[3:])
        self.assertLess(np.dot(velocity, -(near - gains)*velocity), 0.)
        self.assertLess(np.dot(joints, -response.joint_d*joints), 0.)
        zero = np.zeros(6)
        # Cross the reference height while still closing horizontally.
        level = velocity.copy()
        level[2] = 0.
        crossing = response.update(tuning, gains, level, velocity, zero, joints, 1., mass=True)
        np.testing.assert_array_equal(crossing, near)
        away = response.update(tuning, gains, -velocity, velocity, -joints, joints, 1., mass=True)
        self.assertTrue(np.all(away[:3] < near[:3]))
        tool_only = response.update(tuning, gains, velocity, velocity, joints, joints, 0., mass=True)
        np.testing.assert_array_equal(tool_only, near)
        np.testing.assert_array_equal(response.joint_d, 0.)
        fixed = response.update(tuning, gains, velocity, velocity, joints, joints, 1., mass=False)
        np.testing.assert_array_equal(fixed, gains)
        np.testing.assert_array_equal(response.joint_d, 0.)
        np.testing.assert_array_equal(gains, [8., 15., 4., .2, .3, .4])

    def test_diagonal_brake_only_increases_vertical_damping_on_an_upward_return(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        tuning = ab.initial_tuning(self.args)
        response = self.guide_compensation(tuned_impedance=True).rebound
        zero = np.zeros(6)
        gains = np.array([4., 4., 4., .2, .3, .4])

        def vertical(vx, vz, height=0., mass=True):
            error = np.array([-.10, 0., height, 0., 0., 0.])
            twist = np.array([vx, 0., vz, 0., 0., 0.])
            result = response.update(tuning, gains, error, twist, zero, zero, 0., mass=mass)
            np.testing.assert_array_equal(result[3:], gains[3:])
            self.assertLessEqual(result[2], 2. * tuning.gains[2])
            return result[2], response.diagonal_d

        total, extra = vertical(-.15, .20)
        self.assertAlmostEqual(extra, .75)
        self.assertAlmostEqual(total, 5.75)
        self.assertAlmostEqual(response.diagonal_force, -.15)
        self.assertGreater(vertical(-.15, .20, -.06)[1], 0.)
        self.assertEqual(vertical(.15, .20)[1], 0.)
        self.assertEqual(vertical(0., .20)[1], 0.)
        self.assertEqual(vertical(-.15, -.20)[1], 0.)
        self.assertEqual(response.diagonal_force, 0.)
        self.assertEqual(vertical(-.15, 0.)[1], 0.)
        self.assertEqual(vertical(-.15, .20, mass=False), (4., 0.))
        gains[2] = 0.
        self.assertEqual(vertical(-.15, .20), (0., 0.))

    def test_diagonal_brake_uses_only_upward_xy_coupling_within_existing_gain_caps(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        tuning = ab.initial_tuning(self.args)
        response = self.guide_compensation(tuned_impedance=True).rebound
        zero = np.zeros(6)
        gains = np.array([4., 4., 4., .2, .3, .4])
        error = np.array([-.1, 0., -.04, 0., 0., 0.])

        def update(row, vx=-.15, vz=.20, mass=True):
            twist = np.array([vx, 0., vz, 0., 0., 0.])
            return response.update(tuning, gains, error, twist, zero, zero, 0.,
                                   mass=mass, z_mobility=np.asarray(row))

        baseline = update([0., 0., 1.])
        upward = update([-.5, 0., 1.])
        self.assertGreater(response.xy_lift, 0.)
        self.assertGreater(upward[2], baseline[2])
        self.assertAlmostEqual(response.coupled_force, -.2 * (upward[2] - baseline[2]))
        self.assertLessEqual(-response.coupled_force, response.xy_lift)
        np.testing.assert_array_equal(upward[[0, 1, 3, 4, 5]], baseline[[0, 1, 3, 4, 5]])
        np.testing.assert_array_equal(update([.5, 0., 1.]), baseline)
        np.testing.assert_array_equal(update([0., 0., 0.]), baseline)
        self.assertLessEqual(update([-.000001, 0., 1.e-12])[2], 2. * tuning.gains[2])
        for kwargs in (dict(vx=.15), dict(vz=-.2), dict(vz=0.), dict(mass=False)):
            update([-.5, 0., 1.], **kwargs)
            self.assertEqual(response.coupled_force, 0.)
            self.assertEqual(response.diagonal_d, 0.)

    def test_settling_shares_ripple_and_velocity_without_a_latched_rest_pose(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        tuning = ab.initial_tuning(self.args)
        compensation = self.guide_compensation(tuned_impedance=True)
        response = compensation.rebound
        zero = np.zeros(6)
        joint_error = np.array([0., 0., .06, -.06, 0., 0.])
        ripple = np.array([0., 0., .12, .12, 0., 0.])
        velocity = np.array([0., 0., .08, -.08, 0., 0.])

        def update(rate, weight=1., mass=True, pose=zero):
            estimate = GuideEstimate(rate, ripple, np.ones(6))
            response.update(tuning, tuning.gains, pose, zero, joint_error, rate, weight,
                            mass=mass, estimate=estimate)
            return estimate

        estimate = update(velocity)
        # The tool is centered but both joint springs still request twice
        # their friction scale. Only 1/5 of the original relief applies.
        np.testing.assert_allclose(response.trim[2:4], [.0504, -.06])
        np.testing.assert_allclose(response.trim_relief, [.0096, 0.])
        self.assertTrue(np.all(np.abs(response.settle_brake) < .03))
        self.assertLess(response.settle_brake[0], 0.)
        self.assertGreater(response.settle_brake[1], 0.)
        self.assertTrue(np.all(response.settle_brake * velocity[2:4] <= 0.))
        task = joint_error.copy()
        compensation.apply(estimate, task, 1.5, spring=joint_error)
        np.testing.assert_array_equal(compensation.ripple, ripple)
        self.assertGreater(compensation.friction[2], 0.)
        self.assertLess(compensation.friction[3], 0.)
        np.testing.assert_allclose(task, joint_error + ripple + compensation.friction)
        update(zero)
        np.testing.assert_array_equal(response.settle_brake, 0.)
        first = response.trim.copy()
        update(zero)
        np.testing.assert_array_equal(response.trim, first)
        update(velocity, pose=np.array([.2, 0., 0., 0., 0., 0.]))
        self.assertLess(np.max(np.abs(response.settle_brake)), .0001)
        update(velocity, mass=False)
        np.testing.assert_array_equal(response.settle_brake, 0.)
        np.testing.assert_allclose(response.trim[2:4], [.06, -.06])
        update(velocity, weight=0.)
        np.testing.assert_array_equal(response.trim, 0.)
        np.testing.assert_array_equal(response.joint_d, 0.)
        update(velocity)
        compensation.off()
        np.testing.assert_array_equal(response.csv_values(), 0.)

    def test_slow_assist_only_boosts_inward_j3_and_fades_at_both_joint_targets(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        tuning = ab.initial_tuning(self.args)
        compensation = self.guide_compensation(tuned_impedance=True)
        response = compensation.rebound
        zero = np.zeros(6)

        def sample(gap, speed, *, weight=1., mass=True, gain=1.):
            errors = np.array([0., 0., gap, -gap, 0., 0.])
            velocity = np.array([0., 0., speed, -speed, 0., 0.])
            estimate = GuideEstimate(velocity, zero, np.full(6, gain))
            response.update(tuning, tuning.gains, zero, zero, errors, velocity, weight,
                            mass=mass, estimate=estimate)
            spring = np.sign(errors) * .2
            task = spring.copy()
            compensation.apply(estimate, task, 1.5, spring=spring)
            np.testing.assert_allclose(task, spring + compensation.friction)
            return compensation.friction[2:4].copy()

        nominal = .06 * np.tanh(.06 / .05)
        assisted = sample(.14, .06)
        self.assertGreater(assisted[0], nominal)
        self.assertLessEqual(assisted[0], nominal + .30 * .06)
        self.assertLessEqual(abs(assisted[1]), nominal)
        np.testing.assert_allclose(assisted - response.slow_delta, [nominal, -nominal])
        np.testing.assert_allclose(sample(-.14, -.06), -assisted)
        np.testing.assert_allclose(sample(.14, .06, weight=.5), (assisted + [nominal, -nominal]) / 2.)
        for kwargs in (dict(weight=0.), dict(mass=False)):
            np.testing.assert_allclose(sample(.14, .06, **kwargs), [nominal, -nominal])
            np.testing.assert_array_equal(response.slow_delta, 0.)
        self.assertLessEqual(sample(.14, .6)[0], .06)
        for speed in (-.06, 0.):
            np.testing.assert_array_equal(sample(.14, speed), 0.)
            np.testing.assert_array_equal(response.slow_delta, 0.)
        np.testing.assert_array_equal(sample(.14, .06, gain=0.), 0.)
        np.testing.assert_array_equal(response.slow_delta, 0.)
        near = sample(.002, .012)
        self.assertTrue(np.all(np.abs(near) < .06 * np.tanh(.012 / .05)))
        self.assertTrue(np.all(np.abs(near) > 0.))
        # No recovery timer, accumulated bias or previous direction at rest.
        for _ in range(3):
            np.testing.assert_array_equal(sample(.002, 0.), 0.)
            np.testing.assert_array_equal(response.settle_brake, 0.)
        np.testing.assert_allclose(sample(.14, .06), assisted)
        compensation.off()
        np.testing.assert_array_equal(response.csv_values(), 0.)

    def test_low_speed_delta_shares_the_actual_cogging_and_friction_budget(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        tuning = ab.initial_tuning(self.args)
        compensation = self.guide_compensation(tuned_impedance=True)
        response = compensation.rebound
        zero = np.zeros(6)
        j3 = np.eye(6)[2]
        sample = GuideEstimate(.06 * j3, .1 * j3, np.ones(6))
        response.update(tuning, tuning.gains, zero, zero, .14 * j3, sample.velocity,
                        1., mass=True, estimate=sample)
        # Both terms want positive torque, but only .01 N·m remains.
        task = .19 * j3
        compensation.apply(sample, task, .20, spring=.28 * j3)
        np.testing.assert_allclose(task, .20 * j3)
        scale = compensation.ripple[2] / .1
        self.assertTrue(0. < scale < 1.)
        fields = dict(zip(response.CSV_FIELDS, response.csv_values(), strict=True))
        extra = fields["slow_friction_delta_joint3_nm"]
        self.assertGreater(extra, 0.)
        self.assertAlmostEqual(compensation.friction[2] - extra, scale * .06 * np.tanh(.06 / .05))
        # A small restoring request already consumed by ordinary friction
        # must not gain torque from the low-speed correction.
        task = .01 * j3
        compensation.apply(sample, task, .20, spring=.28 * j3)
        self.assertAlmostEqual(compensation.friction[2], .01)
        self.assertEqual(response.slow_delta[0], 0.)

    def test_guide_estimate_masks_unavailable_cogging_and_settling_terms_per_axis(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        tuning = ab.initial_tuning(self.args)
        compensation = self.guide_compensation(tuned_impedance=True)
        response = compensation.rebound
        zero = np.zeros(6)
        motion = np.array([0., 0., .08, .08, 0., 0.])
        error = np.array([0., 0., .06, .06, 0., 0.])
        frame = GuideSample(zero, 0., zero, [], zero)
        first = compensation.estimate(frame, 0., .01, [])
        np.testing.assert_array_equal(first.gain, 0.)
        frame = GuideSample(.1 * motion, .1, motion, [], np.full(6, .1))
        with patch.object(compensation.drive, "ripple_torque", return_value=error.copy()) as ripple:
            sample = compensation.estimate(frame, .1, .1, [2])
            response.update(tuning, tuning.gains, zero, zero, error, motion, 1., mass=True, estimate=sample)
            task = error.copy()
            compensation.apply(sample, task, 1.5, spring=error)
        ripple.assert_called_once()
        self.assertAlmostEqual(response.trim[2], .06)
        self.assertAlmostEqual(response.trim[3], .054)
        self.assertEqual(response.settle_brake[0], 0.)
        self.assertLess(response.settle_brake[1], 0.)
        self.assertEqual(task[2], error[2])
        self.assertGreater(task[3], error[3])
        fields = dict(zip(response.CSV_FIELDS, response.csv_values(), strict=True))
        self.assertAlmostEqual(fields["trim_relief_joint4_nm"], .006)
        self.assertEqual(fields["settle_brake_joint4_nm"], response.settle_brake[1])

    def test_local_spring_is_odd_bounded_and_follows_the_joint_switch(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        tuning = ab.initial_tuning(self.args)
        response = self.guide_compensation(tuned_impedance=True).rebound
        zero = np.zeros(6)

        def trim(delta, weight=1.):
            response.update(tuning, tuning.gains, zero, zero, delta, zero, weight, mass=True)
            return response.trim.copy()

        error = np.array([.1, -.1, .06, -.06, .2, -.2])
        peak = trim(error)
        np.testing.assert_allclose(peak, [0., 0., .06, -.06, 0., 0.])
        np.testing.assert_allclose(trim(-error), -peak)
        np.testing.assert_allclose(trim(error, .5), .5 * peak)
        self.assertTrue(np.all(abs(trim(10. * error)[2:4]) < abs(peak[2:4])))
        response.update(tuning, tuning.gains, zero, zero, error, zero, 1., mass=False)
        np.testing.assert_allclose(response.trim, peak)
        np.testing.assert_array_equal(trim(error, 0.), zero)
        np.testing.assert_array_equal(trim(zero), zero)
        response = RSImpedanceReturn(zero)
        np.testing.assert_array_equal(trim(error), zero)
        self.assertTrue(np.isfinite(response.csv_values()).all())

    def test_tuned_impedance_logs_return_without_changing_gravity_or_recapture(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        self.args.joint_impedance = True
        self.args.torque_limit = 1.5
        compensation = self.guide_compensation(tuned_impedance=True)
        events = iter([(None, .015), *[(None, 0.)]*12, ("release", -.001), (None, 0.),
                       ("off", 0.), ("on", 0.), ("q", 0.)])

        def operator():
            command, delta = next(events)
            self.q[4] += delta
            return command

        with patch.object(ab.pin, "computeFrameJacobian", return_value=np.zeros((6, 6))), \
                patch.object(ab, "read_drag_command", side_effect=operator):
            ab.run(*self.run_args, compensation=compensation)
        with self.csv.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertNotEqual(float(rows[-4]["ripple_joint1_nm"]), 0.)
        self.assertEqual(rows[-4]["release_mark"], "1")
        returning = rows[-3]
        friction = float(returning["friction_joint5_nm"])
        self.assertLess(friction, 0.)
        expected_gravity = ab.checked_feedforward(
            self.run_args[2], self.run_args[2].createData(),
            ab.pad_q_for_model(self.run_args[2], self.initial + [0., 0., 0., 0., .014, 0.]), np.zeros(6))
        np.testing.assert_allclose([float(returning[f"gravity_joint{i}_nm"]) for i in range(1, 7)],
                                   expected_gravity, atol=1.e-12)
        original = -.014 * ab.JOINT_STIFFNESS + .1 * ab.JOINT_DAMPING
        self.assertAlmostEqual(float(returning["task_joint5_nm"]), original + friction)
        for row in rows[-2:]:
            self.assertEqual(float(row["ripple_joint1_nm"]), 0.)
            self.assertEqual(float(row["friction_joint5_nm"]), 0.)
            self.assertNotIn(None, row)
            self.assertTrue(all(float(row[k]) == 0. for k in RSImpedanceReturn.CSV_FIELDS))
        self.assertEqual([r["impedance_on"] for r in rows[-2:]], ["0", "1"])
        self.assertAlmostEqual(float(rows[-1]["position_error_mm"]), 0.)
        report = json.loads(self.csv.with_suffix(".home.json").read_text())
        self.assertTrue(report["home_confirmed"])
        self.assertGreater(report["guidance_compensation"]["peak_friction_nm"][4], 0.)

    def test_mass_return_applies_joint_trim_and_damping_and_resets_both(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        self.args.joint_impedance = True
        self.args.damping_mode = "mass"
        self.args.torque_limit = 1.5
        compensation = self.guide_compensation(tuned_impedance=True)
        # The new angle is observed on the next poll. Hold for one sample at
        # the maximum trim, then move back by 0.001 rad in 10 ms.
        events = iter([*[(None, .01)]*6, (None, 0.), (None, -.001),
                       (None, 0.), ("off", 0.), ("on", 0.), ("q", 0.)])

        def operator():
            command, delta = next(events)
            self.q[2] += delta
            self.q[3] -= delta
            return command

        with patch.object(ab.pin, "computeFrameJacobian", return_value=np.zeros((6, 6))), \
                patch.object(ab, "read_drag_command", side_effect=operator), patch.object(ab, "safe_home_after_drag"):
            ab.run(*self.run_args, compensation=compensation)
        with self.csv.open() as stream:
            rows = list(csv.DictReader(stream))
        held, returning, off, recaptured = rows[-4:]
        for j, sign in ((3, -1.), (4, 1.)):
            self.assertAlmostEqual(float(held[f"spring_trim_joint{j}_nm"]), sign * .06)
            self.assertAlmostEqual(float(held[f"task_joint{j}_nm"]), sign * .18)
            self.assertEqual(float(held[f"return_damping_joint{j}"]), 0.)
            extra_d = float(returning[f"return_damping_joint{j}"])
            self.assertGreater(extra_d, 0.)
            elastic = sign * .059 * ab.JOINT_STIFFNESS + float(returning[f"spring_trim_joint{j}_nm"])
            drag = sign * .1 * (ab.JOINT_DAMPING + extra_d)
            friction = float(returning[f"friction_joint{j}_nm"])
            self.assertAlmostEqual(float(returning[f"task_joint{j}_nm"]), elastic - drag + friction)
        for row in (off, recaptured):
            self.assertTrue(all(float(row[k]) == 0. for k in RSImpedanceReturn.CSV_FIELDS))

    def test_impedance_stream_rates_and_csv_per_feedback(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        self.args.joint_impedance = True
        self.args.damping_mode = "mass"
        self.check_rs_stream()
        with self.csv.open() as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 100)
        np.testing.assert_allclose(np.diff([float(row["time_s"]) for row in rows]), .01)
        self.assertEqual({row["damping_mode"] for row in rows}, {"mass"})

    def test_static_gravity_through_impedance_off_and_guided_home(self):
        _, cfg, native, _, joints, _ = self.run_args
        model = ab.load_identified_rs_model(native)
        self.args.gravity_model = "static"
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        self.args.damping_mode = "mass"
        self.args.joint_impedance = True
        gravity = ab.load_rs_static_gravity(model)
        with patch.object(ab, "read_drag_command", side_effect=[None, "off", "q"]), \
                patch.object(ab, "compute_generalized_gravity", side_effect=AssertionError("model switched")):
            ab.run(self.args, cfg, model, model.getFrameId("gripper_end"), joints, self.csv, gravity_fn=gravity)
        with self.csv.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["impedance_on"] for row in rows], ["1", "0"])
        for row in rows:
            self.assertEqual(row["gravity_model"], "static")
            np.testing.assert_allclose([float(row[f"gravity_{j.name}_nm"]) for j in joints],
                                       gravity(self.initial))
        np.testing.assert_allclose(self.q, 0., atol=1e-12)
        np.testing.assert_allclose([m.send_mit.call_args.args[-1] for m in self.motors],
                                   gravity(np.zeros(6)), atol=1e-12)

    def test_static_gravity_damping_and_preflight(self):
        _, cfg, native, _, joints, _ = self.run_args
        model = ab.load_identified_rs_model(native)
        self.args.gravity_model = "static-no-offset"
        gravity = Mock(wraps=ab.load_rs_static_gravity(model, "static-no-offset"))
        self.args.preflight = True
        ab.run(self.args, cfg, model, model.getFrameId("gripper_end"), joints, self.csv, gravity_fn=gravity)
        gravity.assert_called_once()
        for m in self.motors:
            m.enable.assert_not_called()
        self.args.preflight = False
        with patch.object(ab, "read_drag_command", side_effect=[None, "off", "q"]), \
                patch.object(ab, "safe_home_after_drag"):
            ab.run(self.args, cfg, model, model.getFrameId("gripper_end"), joints, self.csv, gravity_fn=gravity)
        np.testing.assert_allclose([m.send_mit.call_args.args[-1] for m in self.motors], gravity(self.initial))

    def stream_temperature(self, joint):
        read = self.motors[joint].get_state_snapshot

        def next_frame():
            read.return_value.feedback_sequence += 1
            return read.return_value

        read.side_effect = next_frame
        return read.return_value.state

    def test_temperature_warning_keeps_hand_guidance_active(self):
        state = self.stream_temperature(2)
        state.t_mos = self.run_args[1]["temperatures"].alarm_c
        with self.assertLogs("reBotArm_control_py.actuator.temperature", level="WARNING") as messages, \
                patch.object(ab, "read_drag_command", side_effect=[None, "q"]), \
                patch.object(ab, "safe_home_after_drag") as home:
            ab.run(*self.run_args)
        self.assertEqual(len(messages.output), 1)
        self.assertIn("joint3", messages.output[0])
        home.assert_called_once()
        for motor in self.motors:
            motor.enable.assert_called_once()
            self.assertTrue(motor.send_mit.called)

    def test_hot_drive_prevents_enable(self):
        self.motors[3].get_state_snapshot.return_value.state.t_mos = 140.
        with self.assertRaisesRegex(RuntimeError, "joint4 140.0°C"):
            ab.run(*self.run_args)
        for motor in self.motors:
            motor.enable.assert_not_called()
            motor.send_mit.assert_not_called()

    def test_thermal_return_owns_motors_until_settled(self):
        takeover = Event()
        state = self.stream_temperature(1)
        def thermal_mode(*_):
            takeover.set()
            return 0

        self.motors[0].robstride_get_param_i8.side_effect = thermal_mode

        def overheat():
            state.t_mos = 125.
            self.assertTrue(takeover.wait(2.))
            return "q"

        with patch.object(ab, "read_drag_command", side_effect=overheat), \
                patch.object(ab, "safe_home_after_drag") as normal_home, \
                self.assertRaisesRegex(RuntimeError, "joint2 125.0°C"):
            ab.run(*self.run_args)
        normal_home.assert_not_called()
        np.testing.assert_allclose(self.q, 0., atol=1e-9)
        for motor in self.motors:
            motor.disable.assert_called_once()
            self.assertEqual([c.args[0] for c in motor.robstride_set_active_report.call_args_list], [True, False])

    def test_escalation_during_impedance_home_is_logged(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        takeover = Event()
        motor = self.motors[0]
        state = self.stream_temperature(0)

        def thermal_mode(*_):
            takeover.set()
            return 0

        def send(pos, vel, kp, kd, tau):
            self.follow(0, pos, kp)
            if takeover.is_set():
                state.t_mos = 140.

        def normal_home(model, motors, joints, torque_limit, *, gravity_fn=None, **kwargs):
            state.t_mos = 125.
            self.assertTrue(takeover.wait(2.))
            # The foreground's next motion frame must be rejected.
            motors[0].send_mit(99., 0., 0., 0., 0.)

        motor.robstride_get_param_i8.side_effect = thermal_mode
        motor.send_mit.side_effect = send
        with patch.object(ab, "read_drag_command", return_value="q"), \
                patch.object(ab, "safe_home_after_drag", side_effect=normal_home), \
                self.assertRaisesRegex(RuntimeError, "joint1 140.0°C"):
            ab.run(*self.run_args)
        self.assertIn("140.0°C", self.csv.with_suffix(".exit.txt").read_text())
        self.assertFalse(any(c.args[0] == 99. for c in motor.send_mit.call_args_list))
        for drive in self.motors:
            drive.disable.assert_called_once()

    def test_identified_gravity_sent_in_impedance_mode(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        _, cfg, native, _, joints, _ = self.run_args
        model = ab.load_identified_rs_model(native)
        with patch.object(ab, "read_drag_command", side_effect=[None, "off", "q"]), patch.object(ab, "safe_home_after_drag"):
            ab.run(self.args, cfg, model, model.getFrameId("gripper_end"), joints, self.csv)
        expected = ab.compute_generalized_gravity(model, self.initial)
        native_g = ab.compute_generalized_gravity(native, self.initial)[:6]
        self.assertGreater(np.max(np.abs(expected - native_g)), .05)
        np.testing.assert_allclose([m.send_mit.call_args.args[-1] for m in self.motors], expected, atol=1e-12)
        with self.csv.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["impedance_on"] for r in rows], ["1", "0"])
        for row in rows:
            self.assertAlmostEqual(float(row["command_joint3_nm"]), expected[2])
            self.assertEqual(float(row["feedback_joint3_nm"]), 2.)
            self.assertEqual(float(row["feedback_joint3_age_s"]), .001)
            self.assertGreater(int(row["feedback_joint3_sequence"]), 7)

    def test_hand_guidance_only_sends_gravity_and_opposing_drag(self):
        # The following displacement is observed on the next 10 ms sample.
        moves = iter([(None, .0005), (None, .002), (None, .002),
                      ("off", .002), (None, .002), ("on", 0.), ("q", 0.)])
        pose_samples = []

        def operator():
            pose_samples.append(self.q.copy())
            command, step = next(moves)
            self.q[0] += step
            return command

        with patch.object(ab, "read_drag_command", side_effect=operator), \
                patch.object(ab, "safe_home_after_drag") as home:
            ab.run(*self.run_args)
        home.assert_called_once()
        model = self.run_args[2]
        commands = self.drag_torques(6)
        gravity = np.array([ab.checked_feedforward(model, model.createData(),
                            ab.pad_q_for_model(model, q), np.zeros(6)) for q in pose_samples[:-1]])
        drag = commands - gravity
        np.testing.assert_allclose(drag[[0, 3, 4]], 0., atol=1e-10)
        self.assertLess(drag[2, 0], drag[1, 0])
        self.assertLess(drag[5, 0], 0.)  # Back ON in motion, without a second command.
        self.assertLess(drag[1, 0], 0.)
        self.assertLessEqual(np.max(np.abs(drag)), self.args.torque_limit + 1e-12)
        for motor, base in zip(self.motors, ab.BASE_KD):
            self.assertTrue(all(call.args[2] == 0. for call in motor.send_mit.call_args_list))
            self.assertTrue(all(call.args[3] == base for call in motor.send_mit.call_args_list[-6:]))
            motor.disable.assert_called_once()

    def test_hand_guidance_continues_after_fast_drag_until_operator_quits(self):
        steps = iter([.04, -.035, 0.])  # +4 and -3.5 rad/s at 10 ms.
        def move():
            step = next(steps, None)
            if step is None:
                return "q"
            for motor in self.motors:
                motor.disable.assert_not_called()
            self.q[1] += step
        with patch.object(ab, "read_drag_command", side_effect=move):
            ab.run(*self.run_args)
        for motor in self.motors:
            motor.disable.assert_called_once()
        np.testing.assert_allclose(self.q, 0., atol=1e-12)

    def test_impedance_builds_gravity_with_joint_hold_then_releases_at_full_gravity(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        with patch.object(ab, "hand_guide") as drag, patch.object(ab, "safe_home_after_drag"):
            ab.run(*self.run_args)
        drag.assert_called_once()
        _, _, model, _, joints, _ = self.run_args
        gravity = ab.checked_feedforward(model, model.createData(), ab.pad_q_for_model(model, self.q),
                                         np.zeros(len(joints)))
        for i, (motor, joint) in enumerate(zip(self.motors, joints)):
            commands = np.array([c.args for c in motor.send_mit.call_args_list])
            gain = commands[:, 2] / joint.kp
            peak = np.argmax(gain)
            self.assertAlmostEqual(gain[peak], 1.)
            self.assertEqual(gain[-1], 0.)
            self.assertTrue(np.all(np.diff(gain[:peak + 1]) >= 0.))
            self.assertTrue(np.all(np.diff(gain[peak:]) <= 0.))
            self.assertLessEqual(np.max(np.abs(np.diff(gain))), .041)
            np.testing.assert_allclose(commands[peak:, 3], np.maximum(joint.kd * gain[peak:], ab.BASE_KD[i]))
            self.assertTrue(np.all(np.diff(commands[:peak+1, 3]) >= -1e-10))
            np.testing.assert_allclose(commands[gain > 0., 0], self.initial[i])
            np.testing.assert_allclose(commands[:peak, 4], gravity[i] * gain[:peak])
            np.testing.assert_allclose(commands[peak:, 4], gravity[i])

    def test_impedance_captures_settled_pose_after_release_motion(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        peak_kp = self.run_args[4][3].kp
        releasing = False
        self.q[3] = np.deg2rad(.233)

        def sag_on_release(pos, vel, kp, kd, tau):
            nonlocal releasing
            if kp == peak_kp:
                releasing = True
            if releasing and kp < .4 * peak_kp:
                self.q[3] = np.deg2rad(.736)

        self.motors[3].send_mit.side_effect = sag_on_release
        with patch.object(ab, "tool_pose", wraps=ab.tool_pose) as pose, \
                patch.object(ab, "read_drag_command", return_value="q"), patch.object(ab, "safe_home_after_drag") as home:
            ab.run(*self.run_args)
        self.assertAlmostEqual(pose.call_args_list[0].args[-1][3], np.deg2rad(.736))
        home.assert_called_once()
        for motor in self.motors:
            motor.disable.assert_called_once()

    def test_impedance_restores_displaced_stationary_pose_and_recaptures_on_enable(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        self.args.torque_limit = .04
        events = iter([(None, .03), (None, 0.), (None, 0.), ("off", 0.),
                       ("on", 0.), ("q", 0.)])
        poses = []

        def operator():
            command, delta = next(events)
            poses.append(self.q.copy())
            self.q[0] += delta
            return command

        with patch.object(ab, "read_drag_command", side_effect=operator), patch.object(ab, "safe_home_after_drag"):
            ab.run(*self.run_args)
        model = self.run_args[2]
        sent = self.drag_torques(5)
        gravity = [ab.checked_feedforward(model, model.createData(), ab.pad_q_for_model(model, q), np.zeros(6))
                   for q in poses[:-1]]
        task = sent - gravity
        np.testing.assert_allclose(task[[0, 3, 4]], 0., atol=1e-12)
        self.assertLess(task[2, 0], 0.)  # displaced, stationary, spring points back
        self.assertLessEqual(np.max(np.abs(task)), self.args.torque_limit + 1e-12)
        with self.csv.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(row["impedance_on"]) for row in rows], [1, 1, 1, 0, 1])
        self.assertEqual(rows[2]["at_limit"], "1")
        self.assertGreater(float(rows[2]["position_error_mm"]), 0.)
        self.assertEqual(float(rows[-1]["position_error_mm"]), 0.)
        logged = [[float(row[f"task_{joint.name}_nm"]) for joint in self.run_args[4]] for row in rows]
        np.testing.assert_allclose(logged, task, atol=1e-12)
        logged_g = [[float(row[f"gravity_{j.name}_nm"]) for j in self.run_args[4]] for row in rows]
        logged_q = [[float(row[f"q_{j.name}_rad"]) for j in self.run_args[4]] for row in rows]
        np.testing.assert_allclose(logged_g, gravity, atol=1e-12)
        np.testing.assert_allclose(logged_q, poses[:-1])
        self.assertEqual(rows[-1]["ref_tool_elevation_deg"], rows[-1]["tool_elevation_deg"])

    def test_tool_elevation_is_signed_and_independent_of_base_yaw(self):
        for pitch in (-.3, 0., .4):
            rotation = ab.pin.exp3(np.array([0., 0., 1.2])) @ ab.pin.exp3(np.array([0., -pitch, 0.]))
            pose = ab.pin.SE3(rotation, np.zeros(3))
            self.assertAlmostEqual(ab.tool_elevation_deg(pose), np.degrees(pitch))

    def test_all_joint_springs_and_dampers_without_cartesian_torque(self):
        self.args.joint_impedance = True
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        delta = np.array([.015, -.02, .01, -.01, .02, -.015])
        commands = iter(["move", None, None, "off", "on", "q"])

        def operator():
            command = next(commands)
            if command == "move":
                self.q += delta
                return None
            return command

        with patch.object(ab.pin, "computeFrameJacobian", return_value=np.zeros((6, 6))), \
                patch.object(ab, "read_drag_command", side_effect=operator), patch.object(ab, "safe_home_after_drag"):
            ab.run(*self.run_args)
        with self.csv.open() as stream:
            actual = np.array([[float(row[f"task_{j.name}_nm"]) for j in self.run_args[4]]
                               for row in csv.DictReader(stream)])
        spring = -ab.JOINT_STIFFNESS * delta
        np.testing.assert_allclose(actual[1], spring - ab.JOINT_DAMPING * delta * ab.FEEDBACK_HZ)
        np.testing.assert_allclose(actual[2], spring)
        np.testing.assert_allclose(actual[[0, 3, 4]], 0., atol=1e-12)

    def test_default_off_and_start_on_for_terminal_and_panel(self):
        for impedance, limit in ((False, .25), (True, 1.5)):
            for flags in ([], ["--ui"], ["--no-ui"], ["--start-on"], ["--no-ui", "--start-on"]):
                with self.subTest(impedance=impedance, flags=flags), \
                        patch.object(ab.sys, "argv", ["example", "--output", str(self.csv), *flags]), \
                        patch.object(ab.sys.stdin, "isatty", return_value=True), patch.object(ab, "run") as run:
                    self.assertEqual(ab.main(impedance=impedance, default_impedance_limit=1.5), 0)
                    args = run.call_args.args[0]
                    self.assertEqual(args.urdf, ab.DEFAULT_RS_URDF)
                    self.assertRegex(args.gravity_model, r"^urdf-static-[0-9a-f]{12}$")
                    self.assertEqual(args.ui, "--no-ui" not in flags)
                    self.assertEqual(args.start_on, "--start-on" in flags)
                    self.assertEqual(args.torque_limit, limit)

    def test_local_default_and_explicit_override(self):
        ab.LOCAL_RS_URDF.write_bytes(ab.DEFAULT_RS_URDF.read_bytes())
        for flags, expected in (([], ab.LOCAL_RS_URDF), (["--urdf", str(ab.DEFAULT_RS_URDF)], ab.DEFAULT_RS_URDF),
                                (["--gravity-model", "static-121"], None)):
            with patch.object(ab.sys, "argv", ["example", "--preflight", *flags]), patch.object(ab, "run") as run:
                self.assertEqual(ab.main(), 0)
                self.assertEqual(run.call_args.args[0].urdf, expected)
        ab.LOCAL_RS_URDF.write_text("invalid")
        with patch.object(ab.sys, "argv", ["example", "--dry-run"]), self.assertRaises(SystemExit) as error:
            ab.main()
        self.assertEqual(error.exception.code, 2)

    def test_missing_default_urdf_stops_before_can_without_npz_fallback(self):
        with patch.object(ab.sys, "argv", ["example"]), \
                patch.object(ab, "DEFAULT_RS_URDF", self.csv.with_suffix(".urdf")), \
                patch.object(ab, "load_identified_rs_model") as legacy, \
                patch.object(ab, "run") as run, self.assertRaises(SystemExit) as error:
            ab.main()
        self.assertEqual(error.exception.code, 2)
        legacy.assert_not_called()
        run.assert_not_called()

    def test_damping_panel_edits_while_off_and_switches_without_impedance_log(self):
        self.args.ui = True
        self.args.start_on = False
        self.args.ui_torque_max = 1.5
        panel = Mock()
        values = [3., 4., 5., .1, .2, .3, .12]
        apply = dict(action="apply", mode="fixed", values=values)
        actions = iter([None, None, dict(apply, id=1), dict(action="on", id=2),
                        "move", dict(action="off", id=3), dict(action="off", id=4)])

        def read():
            event = next(actions, "close")
            if event == "move":
                self.q[0] += .001
                return None
            if event == "close":
                raise ConnectionError("closed")
            return event

        panel.read.side_effect = read
        with patch.object(ab, "open_panel", return_value=nullcontext(panel)), \
                patch.object(ab, "read_drag_command", return_value=None), \
                patch.object(ab.pin, "computeFrameJacobian", return_value=np.eye(6)), \
                patch.object(ab, "safe_home_after_drag") as home:
            ab.run(*self.run_args)
        home.assert_called_once()
        with self.csv.open() as stream:
            trace = list(csv.DictReader(stream))
        self.assertNotIn("impedance_on", trace[0])
        self.assertEqual({r["phase"] for r in trace}, {"ramp", "observe", "handover", "on", "off"})
        for r in trace:
            if r["phase"] in ("observe", "handover", "on", "off"):
                self.assertEqual(float(r["joint3_kd"]), 1.)
                self.assertEqual(float(r["joint4_kd"]), 1.5)
        states = [c.kwargs for c in panel.publish.call_args_list if "state" in c.kwargs]
        self.assertEqual([s["state"] for s in states], ["OFF", "OFF", "ON", "OFF", "OFF"])
        self.assertEqual(states[1]["values"], values)
        self.assertEqual(states[1]["active_d"], [0.] * 6)
        self.assertEqual(states[2]["active_d"], values[:6])
        self.assertIn("OFF", states[3]["message"])
        self.assertEqual(states[3]["torque"], 0.)
        self.assertEqual(states[4]["torque"], 0.)

    def test_impedance_panel_first_on_anchors_at_current_pose(self):
        self.args.ui = self.args.joint_impedance = True
        self.args.start_on = False
        self.args.ui_torque_max = 1.5
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        panel = Mock()

        events = iter([None, "move", None, dict(action="on", id=1)])

        def read():
            event = next(events, "close")
            if event == "move":
                self.q[0] += .01
                return None
            if event == "close":
                raise ConnectionError("closed")
            return event

        panel.read.side_effect = read
        with patch.object(ab, "open_panel", return_value=nullcontext(panel)), \
                patch.object(ab, "read_drag_command", return_value=None), \
                patch.object(ab, "safe_home_after_drag"):
            ab.run(*self.run_args)
        with self.csv.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["impedance_on"] for r in rows], ["0", "0", "1"])
        self.assertGreater(float(rows[1]["position_error_mm"]), 0.)
        self.assertEqual(float(rows[1]["joint_stiffness"]), 0.)
        self.assertEqual(float(rows[2]["position_error_mm"]), 0.)
        self.assertEqual(float(rows[2]["joint_stiffness"]), ab.JOINT_STIFFNESS)
        np.testing.assert_allclose([float(r["peak_task_nm"]) for r in rows], 0., atol=1e-10)

    def test_impedance_panel_switches_at_boundary_and_off_survives_return(self):
        self.args.ui = self.args.joint_impedance = True
        self.args.ui_torque_max = 1.5
        self.args.start_on = False
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        self.q[1] = 0.
        panel = Mock()
        # Panel commands use the current frame. Position changes arrive next frame.
        actions = iter([(None, -.42), ("on", -.48), ("off", .1), (None, .2), ("on", .2), (None, .2)])
        requests = iter([1, 2, 3])

        def read():
            item = next(actions, None)
            if item is None:
                raise ConnectionError("closed")
            action, next_j2 = item
            if self.q[1] != np.deg2rad(next_j2):
                self.q[0] += 2. * np.pi / 16384.
            self.q[1] = np.deg2rad(next_j2)
            return dict(action=action, id=next(requests)) if action else None

        panel.read.side_effect = read
        with patch.object(ab, "open_panel", return_value=nullcontext(panel)), \
                patch.object(ab, "read_drag_command", return_value=None), patch.object(ab, "safe_home_after_drag"):
            ab.run(*self.run_args)
        with self.csv.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["boundary_support"] for r in rows], list("011000"))
        self.assertEqual([r["impedance_on"] for r in rows], list("010011"))
        for i in (1, 4):
            self.assertGreater(abs(float(rows[i]["joint2_speed_rad_s"])), .03)
            self.assertAlmostEqual(float(rows[i]["position_error_mm"]), 0.)
            self.assertAlmostEqual(float(rows[i]["orientation_error_deg"]), 0.)
        self.assertAlmostEqual(float(rows[-1]["peak_task_nm"]), 0.)
        states = [c.kwargs for c in panel.publish.call_args_list if "state" in c.kwargs]
        self.assertEqual([(s["ack"], s["state"], s["boundary_axes"]) for s in states],
                         [(0, "OFF", ()), (1, "ON", ("J2",)), (2, "OFF", ("J2",)),
                          (2, "OFF", ()), (3, "ON", ())])
        events = json.loads(self.csv.with_suffix(".home.json").read_text())["stream"]["mode_events"]
        self.assertEqual([(e["source"], e["enabled"]) for e in events],
                         [("startup", False), ("panel", True), ("panel", False),
                          ("feedback", False), ("panel", True)])
        np.testing.assert_allclose([e["q_deg"][1] for e in events], [0., -.42, -.48, .1, .2])

    def test_damping_panel_bounds_and_gain_ramp(self):
        initial = ab.initial_tuning(self.args)
        ceiling = ab.tuning_ceiling(initial, 1.5)
        target = ab.Tuning.parse([4., 4., 4., .1, .1, .1, .45], ceiling)
        np.testing.assert_allclose(initial.blend(target, .5).fields(), [6., 6., 6., .3, .3, .3, .35])
        for invalid in ([0.] * 6 + [.25], [17.] + initial.fields()[1:], [1.] * 16,
                        [np.nan] * 7, [1.] * 6 + [1.51]):
            with self.assertRaises(ValueError):
                ab.Tuning.parse(invalid, ceiling)

    def test_ui_joint_switch_ramps_at_rest_and_keeps_original_reference(self):
        self.args.ui = self.args.joint_impedance = True
        self.args.ui_torque_max = 1.5
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        panel = Mock()
        toggle = {"action": "toggle_joints"}
        events = iter([None, "move", dict(toggle, id=1), dict(toggle, id=2), *([None] * 105),
                       dict(toggle, id=3), *([None] * 105)])

        def read():
            event = next(events, "close")
            if event == "move":
                self.q[0] += .01
                return None
            if event == "close":
                raise ConnectionError("closed")
            return event

        panel.read.side_effect = read
        with patch.object(ab, "open_panel", return_value=nullcontext(panel)), \
                patch.object(ab, "read_drag_command", return_value=None), patch.object(ab, "safe_home_after_drag"), \
                patch.object(ab.pin, "computeFrameJacobian", return_value=np.zeros((6, 6))):
            ab.run(*self.run_args)
        with self.csv.open() as stream:
            rows = list(csv.DictReader(stream))
        k = np.array([float(row["joint_stiffness"]) for row in rows])
        self.assertEqual(k[1], ab.JOINT_STIFFNESS)  # Switch while moving is rejected.
        self.assertTrue(0 < k[2] < k[1])
        self.assertEqual(k[107], 0.)
        self.assertTrue(0 < k[108] < k[-1])
        self.assertEqual(k[-1], ab.JOINT_STIFFNESS)
        self.assertEqual(float(rows[107]["task_joint1_nm"]), 0.)
        self.assertAlmostEqual(float(rows[-1]["task_joint1_nm"]), -.01 * k[-1])
        self.assertGreater(float(rows[-1]["position_error_mm"]), 0.)
        self.assertEqual(rows[-1]["position_error_mm"], rows[107]["position_error_mm"])

    def test_ui_edits_apply_at_rest_ramp_and_log_the_actual_settings(self):
        self.args.ui = self.args.joint_impedance = True
        self.args.ui_torque_max = ab.MAX_UI_TORQUE_LIMIT
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        panel = Mock()
        values = ab.initial_tuning(self.args).fields()
        values[0], values[6], values[12], values[13], values[15] = 70., 10., .9, 3., .012
        apply = dict(action="apply", mode="mass", values=values)
        invalid = dict(apply, values=[*values[:15], self.args.ui_torque_max + .01])
        raise_limit = dict(apply, values=[*values[:15], 1.5])
        actions = iter([None, "move", dict(apply, id=1), dict(invalid, id=2),
                        dict(apply, id=3), *([None] * 104), dict(raise_limit, id=4),
                        *([None] * 104), dict(action="release", id=5)])

        def read():
            action = next(actions, "close")
            if action == "move":
                self.q[0] += .01
                return None
            if action == "close":
                raise ConnectionError("closed")
            return action

        panel.read.side_effect = read
        with patch.object(ab, "open_panel", return_value=nullcontext(panel)), \
                patch.object(ab, "read_drag_command", return_value=None), \
                patch.object(ab, "safe_home_after_drag") as home:
            ab.run(*self.run_args)
        home.assert_called_once()
        model, motors, joints, limit = home.call_args.args
        self.assertEqual((model, joints, limit), (self.run_args[2], self.run_args[4], 1.5))
        self.assertEqual([m.motor for m in motors], self.motors)
        with self.csv.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["damping_mode"] for r in rows[:4]], ["fixed", "fixed", "fixed", "mass"])
        k = np.array([float(r["stiffness_x"]) for r in rows])
        self.assertTrue(np.all(np.diff(k) >= 0))
        self.assertTrue(45. < k[10] < 70.)
        self.assertEqual(k[-1], 70.)
        self.assertAlmostEqual(float(rows[-1]["joint_stiffness"]), 3.)
        self.assertEqual(rows[-1]["release_mark"], "1")
        self.assertEqual(rows[-1]["position_error_mm"], rows[2]["position_error_mm"])
        limits = np.array([float(r["torque_limit_nm"]) for r in rows])
        peaks = np.array([float(r["peak_task_nm"]) for r in rows])
        np.testing.assert_allclose(limits[:3], self.args.torque_limit)
        self.assertEqual(limits[3], .012)
        self.assertEqual(rows[3]["at_limit"], "1")
        self.assertTrue(.012 < limits[115] < 1.5)
        self.assertAlmostEqual(limits[-1], 1.5)
        self.assertTrue(np.all(peaks <= limits + 1e-12))
        self.assertTrue(any(call.kwargs["values"][15] == .012 for call in panel.publish.call_args_list
                            if "values" in call.kwargs))
        self.assertTrue(any(call.kwargs.get("ack") == 3 for call in panel.publish.call_args_list))

    def test_rs_edit_ignores_one_count_jitter_but_still_uses_unfiltered_velocity(self):
        self.args.joint_impedance = True
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        tick = 2. * np.pi / 16384.
        # One count per sample, first alternating at rest and then drifting.
        steps = iter([(None, 1), ("mass", 0), ("fixed", 1), (None, 2), ("mass", 2), ("q", 2)])

        def operator():
            command, count = next(steps)
            self.q[1] = self.initial[1] + count * tick
            return command

        with patch.object(ab, "read_drag_command", side_effect=operator), patch.object(ab, "safe_home_after_drag"):
            ab.run(*self.run_args)
        with self.csv.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["damping_mode"] for r in rows], ["fixed", "mass", "fixed", "fixed", "fixed"])
        for row in rows[1:]:
            self.assertGreater(abs(float(row["joint2_speed_rad_s"])), .03)
            self.assertGreater(float(row["peak_task_nm"]), 0.)

    def test_damping_comparison_keeps_reference_and_rejects_switch_in_motion(self):
        self.args.joint_impedance = True
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        steps = iter([(None, .02), ("mass", 0.), ("release", 0.), ("mass", 0.),
                      ("off", 0.), ("mass", 0.), ("q", 0.)])

        def operator():
            command, displacement = next(steps)
            self.q[0] += displacement
            return command

        with patch.object(ab, "read_drag_command", side_effect=operator), patch.object(ab, "safe_home_after_drag"):
            ab.run(*self.run_args)
        with self.csv.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["damping_mode"] for r in rows], ["fixed"] * 3 + ["mass"] * 3)
        self.assertEqual([r["release_mark"] for r in rows], list("001000"))
        self.assertGreater(float(rows[2]["position_error_mm"]), 0.)
        for key in ("position_error_mm", "orientation_error_deg", *(f"task_joint{i}_nm" for i in range(1, 7))):
            self.assertAlmostEqual(float(rows[2][key]), float(rows[3][key]))
        self.assertNotEqual(rows[2]["damping_z"], rows[3]["damping_z"])
        self.assertEqual(float(rows[-1]["damping_z"]), 0.)

    def test_ctrl_c_in_verified_gravity_ramp_finishes_batch_and_skips_drag(self):
        previous = signal.getsignal(signal.SIGINT)
        interrupts = []

        def cancel(pos, vel, kp, kd, tau):
            if self.poll_times and not interrupts:
                interrupts.append(self.now)
                signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            self.follow(2, pos, kp)

        self.motors[2].send_mit.side_effect = cancel
        with patch.object(ab, "hand_guide") as drag:
            ab.run(*self.run_args)
        self.assertEqual(len(interrupts), 1)
        self.assertEqual(signal.getsignal(signal.SIGINT), previous)
        drag.assert_not_called()
        report = json.loads(self.csv.with_suffix(".home.json").read_text())
        self.assertTrue(report["home_confirmed"])
        self.assertNotIn("drag", report["stream"]["phases"])
        self.assertIn("Ctrl+C", report["phase"])
        self.assertEqual(len({m.send_mit.call_count for m in self.motors}), 1)
        for motor in self.motors:
            self.assertEqual(motor.send_mit.call_args.args[0], 0.)
            motor.disable.assert_called_once()

    def test_ctrl_c_during_partial_enable_cannot_run_home(self):
        previous = signal.getsignal(signal.SIGINT)
        self.motors[2].enable.side_effect = lambda: signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        with patch.object(ab, "safe_home_after_drag") as home, self.assertRaises(KeyboardInterrupt):
            ab.run(*self.run_args)
        self.assertEqual(signal.getsignal(signal.SIGINT), previous)
        self.motors[3].enable.assert_not_called()
        home.assert_not_called()

    def test_ctrl_c_in_drag_returns_home_before_disabling(self):
        with patch.object(ab, "read_drag_command", side_effect=KeyboardInterrupt):
            ab.run(*self.run_args)
        for motor, start in zip(self.motors, self.initial):
            targets = [call.args[0] for call in motor.send_mit.call_args_list if call.args[2] > 0]
            self.assertAlmostEqual(targets[0], start)
            self.assertAlmostEqual(targets[-1], 0.)
            self.assertLessEqual(np.max(np.abs(np.diff(targets))), np.deg2rad(45) / ab.GUIDED_RATE_HZ)
            motor.disable.assert_called_once()

    def test_normal_rs_exit_uses_fresh_zero_readback_without_the_dm_unload(self):
        samples = []
        joint = self.run_args[4][1]
        motor = self.motors[1]
        def record(pos, vel, kp, kd, tau):
            samples.append((self.now, pos, kp, kd, tau))
            self.follow(1, pos, kp)
        motor.send_mit.side_effect = record
        with patch.object(ab, "read_drag_command", return_value="q"):
            ab.run(*self.run_args)
        samples = np.array(samples)
        hold = np.flatnonzero((samples[:, 1] == 0.) & (samples[:, 2] == joint.kp))
        self.assertGreater(samples[hold[-1], 0], samples[hold[0], 0])
        self.assertLess(samples[-1, 0] - samples[hold[0], 0], .5)
        np.testing.assert_allclose(samples[-1, 2:4], [joint.kp, joint.kd])
        result = json.loads(self.csv.with_suffix(".home.json").read_text())
        self.assertTrue(result["home_confirmed"] and result["home"]["zero_sent"])
        self.assertEqual(result["home"]["reference_rad"], [0.] * 6)
        self.assertEqual(result["home"]["tolerance_deg"], 1.)
        self.assertEqual(result["home"]["rate_hz"], 250.)
        self.assertAlmostEqual(result["home"]["mean_send_hz"], 250.)
        motor.disable.assert_called_once()

    def test_rs_homing_checks_outgoing_steps_and_holds_on_a_blocked_step(self):
        stream = self.open_stream_fixture()
        guard = Mock()
        guard.edge_clear.return_value = True
        guard.step_contact.side_effect = [None, ("link2", "link5")]
        model, joints = self.run_args[2], self.run_args[4]
        home = ab._RSGuidedReturn(model, stream, joints, None, 250., guard)
        issue = home.attempt()
        self.assertIn("碰撞", issue)
        self.assertFalse(home.plan.confirmed)
        self.assertIsNone(home.plan.zero_sent)
        self.assertIn("link2 / link5", issue)
        blocked = guard.step_contact.call_args_list[-1].args[2]
        sent = np.array([m.send_mit.call_args.args[0] for m in self.motors])
        np.testing.assert_array_equal(sent, home.plan.reference)
        self.assertFalse(np.array_equal(sent, blocked))
        self.assertFalse(any(np.array_equal(c.args[2], self.zero) for c in guard.step_contact.call_args_list))
        with patch.object(ab.b601_exit, "wait_for_retry") as retry:
            home.recover()
        retry.assert_called_once()
        for motor in self.motors:
            motor.disable.assert_not_called()

    def test_j3_recorded_residual_does_not_block_damping_or_impedance_home(self):
        self.q[2] = .012271846644580364
        self.motors[2].send_mit.side_effect = None  # Stays at the recorded +0.703°.
        for index, stiffness in enumerate((None, ab.DEFAULT_STIFFNESS)):
            self.args.stiffness = stiffness
            output = self.csv.with_name(f"guide{index}.csv")
            with patch.object(ab, "read_drag_command", return_value="q"), \
                    patch.object(ab.b601_exit, "wait_for_retry", side_effect=AssertionError("unexpected retry")):
                ab.run(*self.run_args[:-1], output)
            result = json.loads(output.with_suffix(".home.json").read_text())
            self.assertTrue(result["home_confirmed"])
            self.assertAlmostEqual(result["home"]["measured_rad"][2], self.q[2])
            self.assertEqual(result["home"]["reference_rad"], [0.] * 6)

    def test_j3_outside_one_degree_holds_until_explicit_retry(self):
        self.q[2] = np.deg2rad(1.1)
        self.motors[2].send_mit.side_effect = None

        def resolve(service, **kwargs):
            service()
            self.motors[2].disable.assert_not_called()
            self.assertAlmostEqual(self.motors[2].send_mit.call_args.args[0], self.q[2])
            self.q[2] = np.deg2rad(1.)

        with patch.object(ab, "read_drag_command", return_value="q"), \
                patch.object(ab.b601_exit, "wait_for_retry", side_effect=resolve) as retry:
            ab.run(*self.run_args)
        retry.assert_called_once()
        result = json.loads(self.csv.with_suffix(".home.json").read_text())
        self.assertEqual(result["home_attempts"], 2)
        self.assertIn("J3", result["home_issue"])
        self.assertTrue(result["home_confirmed"])

    def test_unload_restores_support_if_arm_moves(self):
        model, joints = self.run_args[2], self.run_args[4]
        self.q[:] = 0.
        def slip(dt):
            self.sleep(dt)
            if ab.HOME_SUPPORT_SECONDS + .49 < self.now < ab.HOME_SUPPORT_SECONDS + .51:
                self.q[0] = np.deg2rad(.6)
        with patch.object(ab.time, "sleep", side_effect=slip):
            ab.unload_at_home(model, model.createData(), self.motors, joints, self.q.copy(), self.q.copy(), self.now)
        gains = np.array([c.args[2] for c in self.motors[0].send_mit.call_args_list])
        self.assertTrue(np.any(np.diff(gains) > 0.))
        self.assertEqual(gains[-1], 0.)
        self.assertGreater(self.now, 2 * ab.HOME_SUPPORT_SECONDS + ab.UNLOAD_SECONDS)

    def test_impedance_reuses_one_checked_command_when_frame_is_late(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        commands = iter([None, "q"])

        def one_cached_batch():
            self.bus.poll_feedback_once.side_effect = self.publish_frame

        def operator():
            command = next(commands)
            if command is None:
                self.bus.poll_feedback_once.side_effect = one_cached_batch
            return command

        with patch.object(ab, "read_drag_command", side_effect=operator):
            ab.run(*self.run_args)
        result = json.loads(self.csv.with_suffix(".home.json").read_text())
        self.assertEqual(result["stream"]["cached_batches"], 1)
        self.assertTrue(result["home_confirmed"])
        for motor in self.motors:
            self.assertEqual(motor.robstride_get_param_f32_host_id.call_count, 2)
        self.assertIn("回零：正常结束", self.csv.with_suffix(".exit.txt").read_text())

    def test_impedance_records_fault_and_disables_without_homing(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS

        def trigger_fault():
            self.motors[2].robstride_get_fault_report.return_value = (4, 0)

        with patch.object(ab, "read_drag_command", side_effect=trigger_fault), patch.object(ab, "safe_home_after_drag") as home:
            with self.assertRaisesRegex(RuntimeError, "joint3 RS 故障"):
                ab.run(*self.run_args)
        home.assert_not_called()
        self.assertIn("手动拖动：joint3 RS 故障 0x4", self.csv.with_suffix(".exit.txt").read_text())
        for motor in self.motors:
            motor.disable.assert_called_once()

    def test_fault_in_drag_skips_home(self):
        with patch.object(ab, "hand_guide", side_effect=RuntimeError("反馈故障")), \
                patch.object(ab, "safe_home_after_drag") as home:
            with self.assertRaisesRegex(RuntimeError, "反馈故障"):
                ab.run(*self.run_args)
        home.assert_not_called()
        for motor in self.motors:
            motor.disable.assert_called_once()

    def test_single_joint5_glitch_keeps_spring_and_uses_only_confirmed_position(self):
        self.args.joint_impedance = True
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        self.q[4] = np.deg2rad(-4.489)
        commands = iter(["inject", None, None, "q"])

        def operator():
            command = next(commands)
            if command == "inject":
                bad_frames = iter([2122307.25, self.q[4], np.nan, self.q[4], self.q[4]])
                self.stream_positions[4] = lambda: next(bad_frames)
                return None
            return command

        with patch.object(ab, "read_drag_command", side_effect=operator), patch.object(ab, "safe_home_after_drag"):
            ab.run(*self.run_args)
        with self.csv.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["position_recheck_joints"] for r in rows], ["", "joint5", "joint5"])
        for row in rows:
            self.assertEqual((row["impedance_on"], row["boundary_support"]), ("1", "0"))
            self.assertEqual(float(row["q_joint5_rad"]), self.q[4])
            self.assertAlmostEqual(float(row["peak_task_nm"]), 0.)
            self.assertAlmostEqual(float(row["spin_rad_s"]), 0.)

    def test_unconfirmed_position_fault_only_repeats_last_verified_command_and_skips_home(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        sent_before = []

        def corrupt_reply():
            self.stream_positions[4] = lambda: 2122307.25
            sent_before.extend(m.send_mit.call_count for m in self.motors)

        with patch.object(ab, "read_drag_command", side_effect=corrupt_reply), patch.object(ab, "safe_home_after_drag") as home:
            with self.assertRaisesRegex(RuntimeError, "joint5 位置反馈复读仍异常"):
                ab.run(*self.run_args)
        home.assert_not_called()
        for motor, before in zip(self.motors, sent_before):
            commands = motor.send_mit.call_args_list[before:]
            self.assertGreaterEqual(len(commands), 2)
            self.assertTrue(all(cmd.args == commands[0].args for cmd in commands))
            motor.disable.assert_called_once()

    def test_recheck_shares_the_original_feedback_deadline(self):
        model, joints = self.run_args[2], self.run_args[4]
        guard = ab.DragPositionCheck(model, self.q.copy(), self.now)
        self.sleep(.08)
        timeouts = []

        def delayed_read(param, host, timeout):
            timeouts.append(timeout)
            self.sleep(.011)
            return 2122307.25 if len(timeouts) == 1 else self.q[4]

        self.motors[4].robstride_get_param_f32_host_id.side_effect = delayed_read
        with self.assertRaisesRegex(RuntimeError, "位置读取超时"):
            ab.read_positions(self.motors, joints, enabled=True, timeout_ms=30, drag_check=guard)
        self.assertEqual(len(timeouts), 2)
        self.assertLess(timeouts[1], timeouts[0])
        self.assertEqual(guard.previous_stamp, 0.)

    def test_rs_boundary_brakes_both_directions_without_dropping_other_axes(self):
        outside = np.array([1, 2, 3, 4])
        q = np.array([.1, -.01, 1.01, -.01, 1.01, .1])
        qd = np.array([0., -1., .25, .1, -.1, 0.])
        task = np.array([-.2, -.15, .15, .2, -.2, .15])
        ab.protect_drag_axes(task, outside, q, qd, np.zeros(6), .25, damping_only=False)
        np.testing.assert_allclose(task, [-.2, .25, -.1, .2, -.2, .15])
        task[1:3] = [-.2, .2]
        ab.protect_drag_axes(task, outside, q, np.zeros(6), np.zeros(6), .25, damping_only=False)
        np.testing.assert_allclose(task, [-.2, 0., 0., .2, -.2, .15])

    def test_boundary_projection_keeps_pure_damping_dissipative(self):
        # Returning J2 was absorbing power from the other axes. The outward
        # component cannot be applied there, even if it would dissipate power.
        task = np.array([.2, -.25, -.05, 0., 0., 0.])
        qd = np.array([1., 1., 1., 0., 0., 0.])
        q = np.array([.1, -.01, .2, .1, .1, .1])
        ab.protect_drag_axes(task, np.array([1]), q, qd, np.zeros(6), .25, damping_only=True)
        self.assertLessEqual(task @ qd, 1.e-12)
        np.testing.assert_allclose(task, [.05, 0., -.05, 0., 0., 0.])

    def test_rs_damping_stays_on_during_j2_crossing(self):
        self.q[1] = 0.
        angles = iter([-.42, -.48, .1, .2])

        def move():
            j2 = next(angles, None)
            if j2 is None:
                return "q"
            self.q[2] += .001
            self.q[1] = np.deg2rad(j2)

        with patch.object(ab, "read_drag_command", side_effect=move), \
                patch.object(ab.pin, "computeFrameJacobian", return_value=np.eye(6)), \
                patch.object(ab, "safe_home_after_drag"):
            ab.run(*self.run_args, gravity_fn=lambda q: np.zeros(6))
        # A recheck adds a poll. Use the trace rather than poll indices.
        with self.csv.open() as stream:
            rows = list(csv.DictReader(stream))[-4:]
        self.assertEqual([r["phase"] for r in rows], ["on", "boundary", "boundary", "on"])
        for row in rows[1:]:
            self.assertLess(float(row["joint3_command_ff_nm"]), 0.)
        events = json.loads(self.csv.with_suffix(".home.json").read_text())["stream"]["mode_events"]
        self.assertEqual([e["boundary_axes"] for e in events], [[], ["J2"], []])
        self.assertTrue(all(e["enabled"] for e in events))

    def test_drag_crossings_keep_impedance_and_original_reference(self):
        self.args.joint_impedance = True
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        self.q[1] = np.deg2rad(.1)
        self.q[3] = np.deg2rad(-89.)
        # Include both reported crossings and one beyond the former 1° cutoff.
        steps = iter([(None, -.452, -90.510), (None, -.557, -91.2), ("on", -.557, -91.2),
                      ("on", .1, -88.), (None, .1, -88.), ("on", .1, -88.), ("q", .1, -88.)])

        def operator():
            for motor in self.motors:
                motor.disable.assert_not_called()
            command, j2, j4 = next(steps)
            self.q[[1, 3]] = np.deg2rad([j2, j4])
            return command

        with patch.object(ab, "read_drag_command", side_effect=operator):
            ab.run(*self.run_args)
        with self.csv.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["boundary_support"] for r in rows], list("011100"))
        self.assertEqual(rows[1]["position_recheck_joints"], "joint2,joint4")
        self.assertEqual([r["impedance_on"] for r in rows], list("111111"))
        self.assertGreater(float(rows[2]["task_joint4_nm"]), 0.)
        self.assertLessEqual(float(rows[2]["peak_task_nm"]), self.args.torque_limit)
        # Even repeated ON commands at and after a crossing must not re-anchor.
        self.assertGreater(float(rows[3]["orientation_error_deg"]), 0.)
        self.assertAlmostEqual(float(rows[5]["orientation_error_deg"]), 1., places=5)
        self.assertGreater(float(rows[5]["peak_task_nm"]), 0.)
        events = json.loads(self.csv.with_suffix(".home.json").read_text())["stream"]["mode_events"]
        changes = [event["boundary_axes"] for event in events if event["source"] == "feedback"]
        self.assertEqual(changes, [["J2", "J4"], []])
        self.assertTrue(all(event["enabled"] for event in events))
        np.testing.assert_allclose(self.q, 0., atol=1e-12)
        for motor in self.motors:
            motor.disable.assert_called_once()

    def test_requested_home_supports_outside_until_arm_returns_and_settles(self):
        self.q[1] = np.deg2rad(-1.1)
        model, joints = self.run_args[2], self.run_args[4]
        def move(dt):
            self.sleep(dt)
            if self.now <= .3:
                for motor, base in zip(self.motors, ab.BASE_KD):
                    self.assertTrue(all(c.args[:4] == (0., 0., 0., base) for c in motor.send_mit.call_args_list))
                    motor.disable.assert_not_called()
            else:
                self.q[1] = 0.

        with patch.object(ab.time, "sleep", side_effect=move):
            q, stamp = ab.settle_before_home(model, self.motors, joints, .25)
        self.assertGreaterEqual(stamp, .5)
        self.assertEqual(q[1], 0.)

    def test_terminal_read_failure_attempts_home_once(self):
        with patch.object(ab, "read_drag_command", side_effect=OSError("terminal closed")), \
                patch.object(ab, "safe_home_after_drag", wraps=ab.safe_home_after_drag) as home:
            ab.run(*self.run_args)
        home.assert_called_once()
        np.testing.assert_allclose(self.q, 0., atol=1e-12)

    def test_return_cannot_reuse_stale_drag_feedback(self):
        before = []

        def stale(*args, **kwargs):
            before.extend(m.send_mit.call_count for m in self.motors)
            self.sleep(.3)

        with patch.object(ab, "hand_guide", side_effect=stale), self.assertRaisesRegex(RuntimeError, "反馈已过期"):
            ab.run(*self.run_args)
        self.assertEqual(before, [m.send_mit.call_count for m in self.motors])
        for motor in self.motors:
            motor.disable.assert_called_once()

    def test_second_interrupt_holds_until_manual_disable(self):
        def disable(service, **kwargs):
            service()
            for motor in self.motors:
                motor.disable.assert_not_called()
                self.assertGreater(motor.send_mit.call_args.args[2], 0.)
            raise ab.b601_exit.HomeUnconfirmed("已选择手动失能，回零未确认")

        with patch.object(ab, "hand_guide", side_effect=KeyboardInterrupt), \
                patch.object(ab._RSGuidedReturn, "attempt", side_effect=KeyboardInterrupt) as home, \
                patch.object(ab.b601_exit, "wait_for_retry", side_effect=disable) as prompt:
            with self.assertRaisesRegex(ab.b601_exit.HomeUnconfirmed, "手动失能"):
                ab.run(*self.run_args)
        home.assert_called_once()
        prompt.assert_called_once()
        result = json.loads(self.csv.with_suffix(".home.json").read_text())
        self.assertFalse(result["home_confirmed"])
        self.assertIn("Ctrl+C", result["home_issue"])
        for motor in self.motors:
            motor.disable.assert_called_once()

    def test_legacy_state_supports_preflight_but_cannot_arm(self):
        for motor in self.motors:
            del motor.get_state_snapshot
            motor.get_state.return_value = SimpleNamespace(arbitration_id=0)
        self.args.preflight = True
        ab.run(*self.run_args)
        self.motors[1].get_state.return_value.arbitration_id = 1 << 16
        with self.assertRaisesRegex(RuntimeError, "joint2 RS 故障"):
            ab.run(*self.run_args)
        self.args.preflight = False
        with self.assertRaisesRegex(RuntimeError, "get_state_snapshot"):
            ab.run(*self.run_args)
        for motor in self.motors:
            motor.ensure_mode.assert_not_called()
            motor.enable.assert_not_called()

    def test_post_enable_measurement_ramp(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        self.motors[-1].enable.side_effect = lambda: self.q.__setitem__(0, .102)
        with patch.object(ab, "read_drag_command", return_value="q"), patch.object(ab, "safe_home_after_drag"):
            ab.run(*self.run_args)
        commands = [call.args for call in self.motors[0].send_mit.call_args_list]
        first_hold = next(cmd for cmd in commands if cmd[2] > 0)
        self.assertAlmostEqual(first_hold[0], .102)
        self.assertLess(first_hold[2], self.run_args[4][0].kp)
        for motor in self.motors:
            motor.disable.assert_called_once()

    def test_enable_motion_uses_new_pose_without_a_stillness_wait(self):
        seen = []
        self.motors[0].enable.side_effect = lambda: seen.append(
            (self.now, self.motors[0].robstride_get_param_f32_host_id.call_count))
        self.motors[-1].enable.side_effect = lambda: self.q.__setitem__(0, .15)
        with patch.object(ab, "hand_guide") as drag, patch.object(ab, "safe_home_after_drag"):
            ab.run(*self.run_args)
        self.assertEqual(seen, [(0., 1)])
        self.assertAlmostEqual(drag.call_args.args[5][0][0], .15)

    def test_hand_guide_uses_stable_post_mode_pose_as_enable_reference(self):
        self.motors[-1].ensure_mode.side_effect = lambda *args: self.q.__setitem__(0, .12)
        with patch.object(ab, "read_drag_command", return_value="q"), patch.object(ab, "safe_home_after_drag"):
            ab.run(*self.run_args)
        self.motors[0].enable.assert_called_once()

    def test_joint4_motion_during_gravity_ramp_reaches_both_modes(self):
        for impedance in (False, True):
            with self.subTest(impedance=impedance):
                self.args.stiffness = ab.DEFAULT_STIFFNESS if impedance else None
                self.q[3] = np.deg2rad(.281)
                start = self.now

                def sag(target, vel, kp, kd, tau):
                    if self.now - start >= .63:
                        self.q[3] = np.deg2rad(.804)

                self.motors[3].send_mit.side_effect = sag
                with patch.object(ab, "hand_guide") as drag, patch.object(ab, "safe_home_after_drag"):
                    ab.run(*self.run_args[:-1], self.csv.with_name(f"motion_{impedance}.csv"))
                q, stamp = drag.call_args.args[5]
                self.assertAlmostEqual(np.degrees(q[3]), .804)
                self.assertGreaterEqual(stamp - start, ab.HOLD_SECONDS)
                expected = ab.compute_generalized_gravity(self.run_args[2], q)[3]
                self.assertAlmostEqual(self.motors[3].send_mit.call_args.args[-1], expected)

    def test_startup_waits_for_wrist_and_keeps_j3_j4_damping_through_handover(self):
        self.args.startup_damping = True
        self.args.start_on = False
        self.args.gravity_model = "static"
        model = ab.load_identified_rs_model(self.run_args[2])
        gravity = ab.load_rs_static_gravity(model)

        def move(dt):
            self.sleep(dt)
            if .8 < self.now < 1.88:
                self.q[3] += .1 * dt

        def operator():
            self.assertFalse(self.csv.exists())  # No disk access while driving.
            return "q" if self.now > 6.5 else None

        with patch.object(ab.time, "sleep", move), patch.object(ab, "read_drag_command", side_effect=operator), \
                patch.object(ab, "safe_home_after_drag"):
            ab.run(self.args, self.run_args[1], model, model.getFrameId("gripper_end"),
                   self.run_args[4], self.csv, gravity_fn=gravity)
        with self.csv.open() as stream:
            rows = list(csv.DictReader(stream))
        index = next(i for i, r in enumerate(rows) if r["phase"] == "handover")
        self.assertEqual({r["phase"] for r in rows}, {"ramp", "observe", "handover", "off"})
        self.assertEqual({r["gravity_model"] for r in rows}, {"static"})
        self.assertAlmostEqual(float(rows[index]["joint4_speed_rad_s"]), 0.)
        self.assertGreater(float(rows[index]["time_s"]), 2.)
        self.assertAlmostEqual(float(rows[-1]["time_s"]) - float(rows[index]["time_s"]),
                               ab.STARTUP_TRACE_AFTER_S, delta=.021)
        indices = [2, *self.write_indices[:len(rows) - 1]]
        for i, motor in enumerate(self.motors):
            cmds = np.array([motor.send_mit.call_args_list[j].args for j in indices])
            np.testing.assert_array_equal(cmds[:, 1:3], 0.)
            self.assertTrue(np.all(np.diff(cmds[:, 3]) >= -1.e-10))
            np.testing.assert_array_equal(cmds[index:, 3], ab.BASE_KD[i])
            if i in (2, 3):
                np.testing.assert_allclose(cmds[:, 3], [float(r[f"joint{i+1}_kd"]) for r in rows])
                np.testing.assert_allclose(cmds[:, 4], [float(r[f"joint{i+1}_command_ff_nm"]) for r in rows])
        for seq, r in enumerate(rows, 7):
            t = float(r["time_s"])
            fraction = min(t / ab.HOLD_SECONDS, 1.)
            self.assertAlmostEqual(float(r["gravity_fraction"]), fraction)
            q = np.array([float(r[f"q_joint{j}_rad"]) for j in range(1, 7)])
            self.assertAlmostEqual(float(r["joint4_command_ff_nm"]), fraction * gravity(q)[3])
            self.assertAlmostEqual(float(r["joint3_gravity_nm"]), fraction * gravity(q)[2])
            self.assertAlmostEqual(float(r["joint3_feedback_nm"]), 2.)
            self.assertEqual(int(r["joint3_feedback_sequence"]), seq)
            self.assertAlmostEqual(float(r["joint3_feedback_age_s"]), .001)

    def test_startup_latches_j3_drift_until_explicit_exit_without_free_drag(self):
        self.args.start_on = True  # Even direct ON must not bypass the handover.
        asks = []
        def operator():
            asks.append(self.now)
            return "on" if len(asks) < 25 else "q"

        def drift(dt):
            self.sleep(dt)
            if 1. < self.now < 1.3:
                self.q[2] += .12 * dt

        with patch.object(ab.time, "sleep", drift), patch.object(ab, "read_drag_command", operator), \
                patch.object(ab, "hand_guide") as drag, self.assertRaisesRegex(RuntimeError, "未进入拖动"):
            ab.run(*self.run_args)
        drag.assert_not_called()
        self.assertGreaterEqual(len(asks), 25)
        with self.csv.open() as stream:
            rows = list(csv.DictReader(stream))
        held = [r for r in rows if r["phase"] == "startup_hold"]
        self.assertGreater(len(held), 20)
        self.assertLess(float(held[0]["time_s"]), 1.3)
        self.assertGreater(float(held[-1]["joint3_kp"]), 0.)
        self.assertTrue(all(float(r["joint3_kd"]) >= 1. for r in held))
        np.testing.assert_allclose(self.q, 0., atol=1.e-8)
        for motor in self.motors:
            motor.disable.assert_called_once()

    def test_wrist_still_moving_prevents_handover_even_after_release(self):
        q = self.initial.copy()
        monitor = ab.HandoverMonitor(q)
        for stamp in np.arange(0., 2.1, .02):
            q[3] += .002
            state = monitor.update(stamp, q, released=True)
            self.assertNotEqual(state, "handover")
        self.assertIn("未停稳", state)

    def test_final_velocity_spike_prevents_handover_even_with_small_span(self):
        q = self.initial.copy()
        monitor = ab.HandoverMonitor(q)
        for t in range(38):
            self.assertEqual(monitor.update(t * .02, q, True), "observe")
        q[2] += .002
        self.assertEqual(monitor.update(.76, q, True), "observe")
        self.assertEqual(monitor.update(.78, q, True), "handover")

    def test_nonfinite_post_enable_sample_still_disables_all(self):
        self.motors[-1].enable.side_effect = lambda: self.q.__setitem__(3, np.nan)
        with self.assertRaisesRegex(RuntimeError, "joint4.*复读仍异常"):
            ab.run(*self.run_args)
        for motor in self.motors:
            motor.disable.assert_called_once()

    def test_confirmed_encoder_jump_on_enable_still_disables_all(self):
        self.motors[-1].enable.side_effect = lambda: self.q.__setitem__(3, 4.)
        with patch.object(ab, "hand_guide") as drag, self.assertRaisesRegex(RuntimeError, "joint4.*复读仍异常"):
            ab.run(*self.run_args)
        drag.assert_not_called()
        for motor in self.motors:
            motor.disable.assert_called_once()

    def test_confirmed_encoder_jump_during_ramp_still_disables_all(self):
        def jump(dt):
            self.sleep(dt)
            self.q[3] = 4.

        with patch.object(ab.time, "sleep", jump), patch.object(ab, "hand_guide") as drag, \
                self.assertRaisesRegex(RuntimeError, "joint4.*复读仍异常"):
            ab.run(*self.run_args)
        drag.assert_not_called()
        for motor in self.motors:
            motor.disable.assert_called_once()

    def test_optional_preflight_reports_motion_without_enabling(self):
        self.args.preflight = True
        self.motors[3].robstride_get_param_f32_host_id.side_effect = (
            lambda *_: np.deg2rad(.281 if self.now < .63 else .804))
        ab.run(*self.run_args)
        for motor in self.motors:
            motor.enable.assert_not_called()

    def test_invalid_first_gravity_prevents_enable(self):
        with patch.object(ab, "compute_generalized_gravity", return_value=np.full(8, np.inf)):
            with self.assertRaisesRegex(RuntimeError, "力矩"):
                ab.run(*self.run_args)
        for motor in self.motors:
            motor.enable.assert_not_called()

    def test_joint3_tolerance_is_for_feedback_only(self):
        self.q[2] = np.deg2rad(-.2)
        with patch.object(ab, "read_drag_command", return_value="q"):
            ab.run(*self.run_args)
        self.assertTrue(all(call.args[0] >= 0 for call in self.motors[2].send_mit.call_args_list))
        for index, angle in ((2, -.201), (1, -.201)):
            q = self.initial.copy()
            q[index] = np.deg2rad(angle)
            with self.subTest(index=index), self.assertRaisesRegex(RuntimeError, f"joint{index+1}"):
                ab.checked_hold_position(self.run_args[2], q)

    def test_joint2_zero_tolerance_in_hand_guidance(self):
        self.q[1] = np.deg2rad(-.2)
        model = self.run_args[2]
        hold = ab.checked_hold_position(model, self.q)
        self.assertEqual(hold[1], 0.)
        with self.assertRaisesRegex(RuntimeError, "joint2"):
            ab.check_limits(model, self.q, measured=False)
        self.args.preflight = True
        ab.run(*self.run_args)
        self.args.preflight = False
        with patch.object(ab, "read_drag_command", return_value="q"):
            ab.run(*self.run_args)
        for motor in self.motors:
            motor.enable.assert_called_once()

    def test_rs_damping_accepts_negative_j2_at_preflight_and_handover(self):
        self.q[1] = -.00456  # Recorded J2 reading at startup.
        self.args.preflight = True
        ab.run(*self.run_args)
        for motor in self.motors:
            motor.enable.assert_not_called()
        self.args.preflight = False
        with patch.object(ab, "read_drag_command", side_effect=[None, "q"]), \
                patch.object(ab, "safe_home_after_drag"):
            ab.run(*self.run_args)
        with self.csv.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[-1]["phase"], "boundary")
        self.assertAlmostEqual(float(rows[-1]["q_joint2_rad"]), -.00456)
        for motor in self.motors:
            motor.enable.assert_called_once()

    def test_rs_impedance_never_pulls_outside_joint_to_projected_target(self):
        self.args.stiffness = ab.DEFAULT_STIFFNESS
        self.args.joint_impedance = True
        self.q[1] = 0.

        def finish_enable():
            # Drive acknowledgements are separate from the first read deadline.
            self.sleep(2 * ab.MAX_SAMPLE_SECONDS)
            self.q[1] = -.00456

        self.motors[-1].enable.side_effect = finish_enable
        with patch.object(ab, "read_drag_command", side_effect=[None, "q"]), \
                patch.object(ab, "safe_home_after_drag"):
            ab.run(*self.run_args)
        self.assertTrue(any(c.args[2] > 0. for c in self.motors[0].send_mit.call_args_list))
        for cmd in self.motors[1].send_mit.call_args_list:
            self.assertGreaterEqual(cmd.args[0], 0.)
            self.assertEqual(cmd.args[2], 0.)
        with self.csv.open() as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["boundary_support"], "1")
        self.assertEqual(row["impedance_on"], "1")
        self.assertAlmostEqual(float(row["peak_task_nm"]), 0.)
        self.assertAlmostEqual(float(row["q_joint2_rad"]), -.00456)

    def test_joint2_braking_before_lower_stop(self):
        # Last successful real sample: 0.652 degrees and -73.6 deg/s.
        speeds = np.deg2rad(-73.6)
        angles = [15., 12., 8., 4., .652, 0., -.15]
        commands = [ab.brake_near_joint2_lower_limit(-.2, np.deg2rad(a), speeds, .4) for a in angles]
        np.testing.assert_allclose(commands[:2], -.2)
        self.assertTrue(np.all(np.diff(commands) >= 0.))
        self.assertGreater(commands[4], .39)
        np.testing.assert_allclose(commands[-2:], .4)
        self.assertEqual(ab.brake_near_joint2_lower_limit(.23, 0., .1, .4), .23)
        self.assertEqual(ab.brake_near_joint2_lower_limit(0., 0., 0., .4), 0.)

    def test_partial_enable_failure_disables_attempted_drives(self):
        self.motors[2].enable.side_effect = RuntimeError("missing enable ACK")
        with self.assertRaisesRegex(RuntimeError, "enable ACK"):
            ab.run(*self.run_args)
        for motor in self.motors[:3]:
            motor.disable.assert_called_once()
        for motor in self.motors[3:]:
            motor.enable.assert_not_called()

    def test_protection_with_valid_encoder_stops_and_disables(self):
        motor = self.motors[2]
        motor.robstride_get_fault_report.side_effect = lambda: (int(self.now > 2.2), 0)
        with patch.object(ab, "read_drag_command", return_value=None), self.assertRaisesRegex(RuntimeError, "joint3 RS 故障"):
            ab.run(*self.run_args)
        for motor in self.motors:
            motor.disable.assert_called_once()

    def test_stale_disabled_and_status_fault_rejected(self):
        motor = self.motors[0]
        snapshot = motor.get_state_snapshot.return_value
        for age, status, flags in ((.2, 2, 0), (.01, 0, 0), (.01, 2, 4)):
            with self.subTest(age=age, status=status, flags=flags):
                snapshot.feedback_age_s = age
                snapshot.state.status_code = status
                snapshot.state.arbitration_id = flags << 16
                with self.assertRaises(RuntimeError):
                    ab.check_motor_status(motor, self.run_args[4][0], True)


class EndPoseStartupTests(TestCase):
    def test_start_uses_latest_pose_or_disconnects_on_missing_feedback(self):
        for failed in (False, True):
            with self.subTest(failed=failed):
                robot = RebotArm("rebotarm_rs.yaml")
                ctrl = RebotArmEndPose(robot, use_gravity_ff=False)
                pose = np.array([.1, .2, .3, .4, .5, .6])
                arm, gripper = Mock(), Mock()
                arm.read_hold_positions.side_effect = [pose - .001, RuntimeError("missing") if failed else pose]
                gripper.read_hold_positions.return_value = [.25]
                with patch.object(ctrl, "_arm_group", arm), patch.object(ctrl, "_gripper_group", gripper), \
                        patch.object(robot, "connect"), patch.object(robot, "disconnect") as disconnect, \
                        patch.object(robot, "start_control_loop") as start:
                    if failed:
                        with self.assertRaisesRegex(RuntimeError, "missing"):
                            ctrl.start()
                        start.assert_not_called()
                        disconnect.assert_called_once()
                    else:
                        start.side_effect = lambda cb: cb(robot, .01)
                        ctrl.start()
                        np.testing.assert_array_equal(arm.send_mit.call_args.args[0], pose)
                        np.testing.assert_array_equal(gripper.send_mit.call_args.args[0], [.25])
