import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
import pytest

from reBotArm_control_py.kinematics import (
    compute_fk, get_arm_joint_count, get_end_effector_frame_id, get_joint_limits, load_robot_model,
)
from reBotArm_control_py.trajectory import MotionLimits, TrajPlanParams, TrajProfile, track_trajectory
from reBotArm_control_py.trajectory.collision import CollisionChecker
from reBotArm_control_py.trajectory.planning import MotionPlanner
from reBotArm_control_py.trajectory.smooth import Reference, plan_joints
from reBotArm_control_py.trajectory.stream import ReferenceStream

ROOT = Path(__file__).resolve().parents[1]
BOUNDS = (-np.full(6, 3.), np.full(6, 3.))
LIMITS = MotionLimits().arrays()
START = np.array([.15, .77, 1.24, -.25, .25, -.22])
# Both endpoints are clear, but the interior of the direct joint path collides.
BLOCKED_EDGES = {
    "RS": [[.837028, 2.400633, 1.525690, .441471, -.469569, -2.472671],
           [1.139528, 1.445036, .318207, -.375662, -1.399216, -2.191681]],
    "DM": [[1.451664, -3.086989, -2.684106, -.027757, -.649089, -3.110662],
           [-1.048574, -1.973621, -.573409, 1.556923, -1.354811, -2.041744]],
}


def test_return_step_probes_each_pose_once_and_rechecks_next_packet():
    checker = object.__new__(CollisionChecker)
    q = np.zeros(6)
    target = q.copy()
    target[0] = np.deg2rad(.75)
    calls = []
    checker.contact = lambda pos: calls.append(float(pos[0]))
    assert checker.step_contact(q, q, target) is None
    np.testing.assert_allclose(calls, [0., target[0] / 2, target[0]])
    calls.clear()
    assert checker.step_contact(q, q, q) is None
    assert calls == [0.]
    checker.contact = lambda pos: ("link2", "link5") if pos[0] == target[0] / 2 else None
    assert checker.step_contact(target, q, target) == ("link2", "link5")
    assert checker.step_contact(q, target, target) == ("link2", "link5")


@pytest.fixture(params=["RS", "DM"], scope="module")
def robot(request):
    v = request.param
    path = ROOT / f"urdf/{v}/urdf/ReBot_Arm_{v}.urdf"
    m = load_robot_model(path)
    checker = CollisionChecker(path)
    plan = MotionPlanner(m, get_end_effector_frame_id(m), checker, LIMITS, TrajPlanParams(dt=.01))
    return v, m, checker, plan


def test_pinned_public_model_manifest():
    from tools.sync_b601_models import REVISION

    root = ROOT / "urdf"
    manifest = json.loads((root / "source.json").read_text())
    assert manifest["revision"] == REVISION
    expected = {"SOURCE_LICENSE.txt"}
    for variant, count in (("RS", 42), ("DM", 46)):
        path = root / variant / "urdf" / f"ReBot_Arm_{variant}.urdf"
        expected.add(path.relative_to(root).as_posix())
        meshes = {(path.parent / m.attrib["filename"]).resolve(strict=True).relative_to(root).as_posix()
                  for m in ET.parse(path).iter("mesh")}
        assert len(meshes) == count
        expected.update(meshes)
    assert set(manifest["sha256"]) == expected
    for relative, digest in manifest["sha256"].items():
        assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == digest


def test_model_mapping_and_limits(robot):
    v, m, checker, plan = robot
    assert m.nq == m.nv == 8 and get_arm_joint_count(m) == 6
    assert list(m.names)[1:7] == [f"joint{i}" for i in range(1, 7)]
    fingers = ["gripper_joint1", "gripper_joint2"] if v == "RS" else ["finger_left", "finger_right"]
    assert list(m.names)[7:] == fingers
    assert not m.existJointName("pinion_joint")
    assert m.existFrame("gripper_pinion")
    assert m.frames[m.getFrameId("gripper_pinion")].parentJoint == 6
    assert m.frames[plan.frame_id].name == ("end_link" if v == "DM" else "gripper_end")
    limits = np.array(get_joint_limits(m))
    np.testing.assert_array_equal(limits.T, [m.lowerPositionLimit, m.upperPositionLimit])
    np.testing.assert_allclose(limits[1:3], [[0, 3.14]]*2 if v == "RS" else [[-3.14, 0]]*2)
    np.testing.assert_allclose(np.diff(limits[6:], axis=1), .05)
    np.testing.assert_allclose(m.velocityLimit[6:], [.024, .024])
    np.testing.assert_allclose(m.effortLimit[6:], [32., 32.])
    np.testing.assert_allclose([b.mass for b in m.inertias[7:]], [.0559, .0559])
    xyz, _, _ = compute_fk(m, pin.neutral(m))
    np.testing.assert_allclose(plan.pose(np.zeros(6)).translation, xyz)
    with pytest.raises(ValueError):
        compute_fk(m, pin.neutral(m), "no_such_tcp")
    checker.validate(np.zeros(6))
    with pytest.raises(ValueError):
        checker.validate(np.full(6, np.nan))


def test_discrete_collision_detects_interior_and_rechecks_detour(robot):
    v, _, checker, plan = robot
    start, goal = np.array(BLOCKED_EDGES[v])
    checker.validate(start)
    checker.validate(goal)
    assert not checker.edge_clear(start, goal)
    with pytest.raises(ValueError, match="Collision"):
        plan.joints(Reference.rest(start), [goal])
    path = plan.joints(Reference.rest(start), [goal], detour=True)
    assert len(path.widths) > 1
    path.check(checker)
    np.testing.assert_allclose(path.goal, goal)
    with pytest.raises(ValueError, match="search budget"):
        checker.route(start, goal, attempts=0)


@pytest.mark.parametrize("profile", list(TrajProfile))
def test_cartesian_clik_profiles_require_all_samples(robot, profile):
    v, m, checker, source = robot
    plan = MotionPlanner(m, source.frame_id, checker, LIMITS, TrajPlanParams(dt=.01, profile=profile))
    sign = 1 if v == "RS" else -1
    q = START * sign
    target = plan.pose(q + sign * np.array([.12, .08, -.1, .07, -.1, .13]))
    path = plan.cartesian(Reference.rest(q), target, 1.5, linear=False, tracker=track_trajectory)
    assert 1.49 < path.duration < 3.5
    np.testing.assert_allclose(plan.pose(path.goal).homogeneous, target.homogeneous, atol=1.e-8)

    def failed_sample(*args, **kwargs):
        trajectory = track_trajectory(*args, **kwargs)
        trajectory[len(trajectory)//2].ik_success = False
        return trajectory

    with pytest.raises(ValueError, match="unsolved"):
        plan.cartesian(Reference.rest(q), target, 1., linear=False, tracker=failed_sample)


def test_xyz_line_is_straight_and_orientation_is_fixed(robot):
    v, _, _, plan = robot
    q = START if v == "RS" else -START
    pose = plan.pose(q)
    delta = np.array([.025, -.03, .035])
    target = pin.SE3(pose.rotation, pose.translation + delta)
    path = plan.cartesian(Reference.rest(q), target, 1.5, linear=True, tracker=track_trajectory)
    for t in np.linspace(0., path.duration, 101):
        phase = t / path.duration
        s = phase**3 * (10 - 15 * phase + 6 * phase**2)
        actual = plan.pose(path.sample(t).q)
        np.testing.assert_allclose(actual.translation, pose.translation + s * delta, atol=1.e-6)
        assert np.linalg.norm(pin.log3(actual.rotation.T @ pose.rotation)) < 1.e-5


def test_uneven_cartesian_knots_survive_refinement_and_retiming(robot):
    variant, _, _, plan = robot
    start = Reference.rest(START if variant == "RS" else -START)
    origin = plan.pose(start.q)

    def target(u):
        displacement = np.array([.025, -.03, .035]) * u**3 * (10. - 15.*u + 6.*u**2)
        return pin.SE3(origin.rotation, origin.translation + displacement)

    fractions = np.array([0., .17, .75, 1.])
    path = plan.curve(start, target, 3, .1, tracker=track_trajectory, fractions=fractions)
    assert path.duration > .1 and len(path.times) > len(fractions)
    for fraction in fractions:
        t = fraction * path.duration
        assert np.min(abs(path.times - t)) < 1e-12
        np.testing.assert_allclose(plan.pose(path.sample(t).q).homogeneous, target(fraction).homogeneous, atol=1e-8)
    for t in path.times[1:-1]:
        left, right = path.sample(t - 1e-9), path.sample(t + 1e-9)
        np.testing.assert_allclose(left.v, right.v, atol=1e-7)
        np.testing.assert_allclose(left.a, right.a, atol=1e-7)
    for invalid in ([0., 1.], [0., .6, .6, 1.], [0., np.nan, .7, 1.], [0., .1, .3, .9]):
        with pytest.raises(ValueError, match="fractions"):
            plan.curve(start, target, 3, .1, tracker=track_trajectory, fractions=invalid)


def test_asymmetric_limits_and_quintic_derivative_continuity():
    rng = np.random.default_rng(17)
    limits = MotionLimits(velocity=(.5, .7, .8, 1.3, 1., .4), acceleration=1.7, jerk=11.).arrays()
    points = rng.normal(0., .15, size=(7, 6))
    path = plan_joints(Reference.rest(START), points, BOUNDS, limits, duration=.1)
    assert path.duration > .1
    for t, target in zip(path.times[1:], points):
        np.testing.assert_allclose(path.sample(t).q, target, atol=1.e-10)
        left, right = path.sample(t-1.e-9), path.sample(t+1.e-9)
        np.testing.assert_allclose(left.v, right.v, atol=1.e-7)
        np.testing.assert_allclose(left.a, right.a, atol=1.e-7)
    samples = [path.sample(t) for t in np.linspace(0., path.duration, 1501)]
    v, a = np.array([r.v for r in samples]), np.array([r.a for r in samples])
    jerk = np.diff(a, axis=0) * 1500 / path.duration
    assert (np.abs(v) <= limits[0] + 1.e-8).all()
    assert (np.abs(a) <= limits[1] + 1.e-8).all()
    assert (np.abs(jerk) <= limits[2] + 1.e-8).all()
    assert not v[[0, -1]].any() and not a[[0, -1]].any()


def test_nonzero_handoff_reversal_does_not_revert_to_rest():
    stream = ReferenceStream(START, .002, LIMITS)
    first = stream.join(at_rest=False, lookahead=.08)
    forward = plan_joints(first.start, [START + .35], BOUNDS, LIMITS)
    assert stream.install(first, forward)
    for _ in range(170):
        stream.advance(.002, stream.ref.q)
    prev = stream.ref
    for offset in (.24, .16, -.18):
        join = stream.join(at_rest=False, lookahead=.08)
        assert join.start.v[0] > .4 and abs(join.start.a[0]) > .1
        assert join.phase == pytest.approx(.42)
        reverse = plan_joints(join.start, [START + offset], BOUNDS, LIMITS)
        np.testing.assert_allclose(reverse.sample(0.).v, join.start.v)
        np.testing.assert_allclose(reverse.sample(0.).a, join.start.a)
        assert stream.install(join, reverse)
        for _ in range(10):
            prev = stream.advance(.002, stream.ref.q)
    for _ in range(1000):
        ref = stream.advance(.002, prev.q)
        assert np.max(abs(ref.v - prev.v)) < .0050001
        assert np.max(abs(ref.a - prev.a)) < .040001
        prev = ref
    assert stream.path is reverse
    np.testing.assert_allclose(stream.ref.q, START - .18)
    assert not stream.install(join, reverse)


def test_long_trajectories_are_not_rejected_by_size_or_duration():
    goals = np.linspace(START, START + .1, 2050)[1:]
    path = plan_joints(Reference.rest(START), goals, BOUNDS, LIMITS, duration=600.)
    assert path.duration == pytest.approx(600.)
    np.testing.assert_allclose(path.sample(path.duration).q, goals[-1])


def test_lag_paces_instead_of_failing_and_dwell_has_hysteresis():
    stream = ReferenceStream(START, .002, LIMITS)
    join = stream.join(at_rest=False, lookahead=.08)
    path = plan_joints(join.start, [START + .1], BOUNDS, LIMITS, duration=1.5)
    stream.install(join, path)
    for _ in range(100):
        stream.advance(.002, stream.ref.q - .04)
    assert 0 < stream.pace < 1
    previous = stream.phase
    stream.advance(.04, stream.ref.q)
    assert 0 <= stream.phase - previous <= .0024
    stream.advance(.002, stream.ref.q + .15)
    stream.elapsed = 10.
    stream.advance(.002, stream.ref.q)
    stream.phase = path.duration
    assert not stream.settled(.08, .009, .01, 1.9, .01, .01)
    assert not stream.settled(.08, .018, .01, 1.9, .01, .01)
    assert not stream.settled(.08, .009, .01, 1.9, .01, .01)
    assert stream.settled(.08, .011, .01, 2.1, .01, .01)
    assert stream.path is None


@pytest.mark.parametrize("targets", [[], [[0.]*7], [[np.nan]*6], [[4.]*6], [[0.]*6]*2048 + [[4.]*6]])
def test_invalid_trajectory(targets):
    with pytest.raises(ValueError):
        plan_joints(Reference.rest(START), targets, BOUNDS, LIMITS)


def test_rs_local_wrist_limit_branch_retry():
    # Trial 416 of the reproducible paired workspace sweep, seed 7549.
    path = ROOT / "urdf/RS/urdf/ReBot_Arm_RS.urdf"
    model = load_robot_model(path)
    planner = MotionPlanner(model, get_end_effector_frame_id(model), CollisionChecker(path),
                            LIMITS, TrajPlanParams())
    q0 = np.array([-.942473013, 1.399414338, 2.877703402, -.865662317, 1.069165153, -2.170892886])
    q1 = np.array([-.679719711, 1.307105222, 2.806840871, -1.203616745, 1.553346363, -2.168041034])
    target = planner.pose(q1)
    route = planner.pose_path(Reference.rest(q0), target, 1.)
    assert np.linalg.norm(pin.log6(planner.pose(route.goal).inverse() * target).vector) < 1.e-7
    assert np.linalg.norm(route.goal - q0) <= np.linalg.norm(q1 - q0) + .01
    assert np.all(route.goal <= planner.bounds[1])
