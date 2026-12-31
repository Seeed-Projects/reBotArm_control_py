"""Seven simulated MotorBridge drives behind the real actuator groups and thermal guard."""
import csv
import io
from types import SimpleNamespace
import time
import threading
from unittest.mock import patch

from motorbridge import Mode
from motorbridge.models import MotorState, MotorStateSnapshot
import numpy as np
import pytest

pytest.importorskip("mujoco")

from reBotArm_control_py.actuator import RebotArm
from reBotArm_control_py.controllers import RebotArmEndPose
from reBotArm_control_py.simulation.plant import SimulatedArm, SimulationOptions
from reBotArm_control_py.simulation.scenarios import cases, poses, submit


class _Motor:
    def __init__(self, bus, i, joint):
        self.bus, self.i, self.joint = bus, i, joint
        self.rs = joint.vendor == "robstride"
        self.mode = None
        self.sequence = self.status = self.fault = self.writes = 0
        self.age = .002
        self.report = False

    def _position(self):
        return self.bus.sim.feedback[0][self.i] if self.i < 6 else .15

    def get_state(self):
        j = self.joint
        arb = (self.status << 22 | j.motor_id << 8 | j.feedback_id) if self.rs else j.feedback_id
        v = self.bus.sim.feedback[1][self.i] if self.i < 6 else 0.
        return MotorState(j.motor_id, arb, self.status, self._position(), v, 0., 28., 29., self.fault)

    def get_state_snapshot(self):
        if self.rs and self.report:
            self.sequence += 1
        return MotorStateSnapshot(self.get_state(), self.age, self.sequence)

    def request_feedback(self):
        self.sequence += 1

    def ensure_mode(self, mode, timeout):
        self.mode = mode

    def write_register_f32(self, number, value):
        assert not self.rs and number in (25, 26, 27, 28) and np.isfinite(value)

    def robstride_set_active_report(self, value):
        self.report = value

    def robstride_get_param_f32_host_id(self, address, host, timeout):
        assert self.rs and self.report and address == 0x7019 and host == self.joint.feedback_id
        return self._position()

    def enable(self):
        self.status = 2 if self.rs else 1

    def disable(self):
        self.status = 0

    def _emit(self, mode, packet):
        assert self.status != 0 and self.mode == mode
        self.bus.packets.append((self.i, packet))
        self.writes += 1
        self.sequence += 1

    def send_mit(self, *args):
        self._emit(Mode.MIT, args)

    def send_pos_vel(self, *args):
        self._emit(Mode.POS_VEL, args)


class _Bus:
    def __init__(self, sim, joints):
        self.sim = sim
        self.packets = []
        self.motors = [_Motor(self, i, j) for i, j in enumerate(joints)]

    def add_robstride_motor(self, motor_id, feedback_id, model):
        return self.motors[motor_id-1]

    add_damiao_motor = add_robstride_motor

    def disable_all(self):
        for drive in self.motors:
            drive.disable()

    def poll_feedback_once(self):
        pass

    def shutdown(self):
        pass

    def close(self):
        assert not any(m.status or m.report for m in self.motors)


class _OfflineArm(RebotArm):
    def __init__(self, variant, start, *, rate=None):
        super().__init__(f"rebotarm_{variant}.yaml", rate=rate)
        self.sim = SimulatedArm(variant, start, options=SimulationOptions(rate_hz=rate))
        self.bus = _Bus(self.sim, self._all_joints)

    def _make_controller(self, vendor):
        return self.bus

    @property
    def control_loop_active(self):
        return self._running

    def start_control_loop(self, callback, rate=None):
        self._ctrl_fn = callback
        self._running = True
        self.sim.arm.enable()
        self.sim.arm.mode = "mit" if self.bus.motors[0].mode == Mode.MIT else "posvel"

    def step(self):
        assert not self.bus.packets
        self._ctrl_fn(self, self.sim.dt)
        if not self.control_loop_active:
            return
        assert [j for j, p in self.bus.packets] == list(range(7))
        assert self.bus.packets[-1][1][0] == .15
        packets = np.asarray([p for j, p in self.bus.packets[:6]]).T
        self.bus.packets.clear()
        if self.sim.arm.mode == "mit":
            self.sim.arm.send_mit(*packets)
        else:
            self.sim.arm.send_pos_vel(*packets)
        self.sim.advance()


@pytest.mark.parametrize("variant,mode", [("rs", "mit"), ("dm", "mit"), ("dm", "posvel")])
def test_real_groups_temperature_and_bridge_with_simulated_drives(variant, mode):
    case = cases(variant)[1]
    robot = _OfflineArm(variant, case.start)
    ctrl = RebotArmEndPose(robot, arm_control_mode=mode)
    clock = SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: None)
    with patch("reBotArm_control_py.actuator.rebotarm.time", clock):
        ctrl.start()
        try:
            assert len(robot._protection.armed) == 7
            robot.step()
            np.testing.assert_allclose(robot.sim.reference, case.start)
            assert submit(ctrl, case, poses(robot.sim, case)[1])
            for _ in range(2500):
                robot.step()
                if not ctrl.is_moving():
                    break
            assert ctrl.wait_until_idle(0) and ctrl.last_error is None
            assert np.linalg.norm(robot.sim.data.qpos - case.goals[0]) < .003
            written = robot.sim.writes
            assert all(m.writes == written for m in robot.bus.motors)
            # The SDK's 100 ms deadline also applies to the gripper.
            robot.bus.motors[6].age = .07
            robot.step()
            assert robot.control_loop_active
            robot.bus.motors[6].age = .12
            robot.step()
            assert not robot.control_loop_active and "stale" in ctrl.last_error
            assert not robot.bus.packets and not any(m.status for m in robot.bus.motors)
        finally:
            ctrl.end(home=False)
        assert not any(m.report for m in robot.bus.motors)


@pytest.mark.parametrize("variant", ["rs", "dm"])
def test_unconfirmed_enable_disarms_before_first_packet(variant):
    robot = _OfflineArm(variant, cases(variant)[1].start)
    ctrl = RebotArmEndPose(robot)
    robot.bus.motors[2].enable = lambda: None
    clock = SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: None)
    with patch("reBotArm_control_py.actuator.rebotarm.time", clock):
        with pytest.raises(RuntimeError, match="acknowledgement"):
            ctrl.start()
    assert not robot.bus.packets and not robot.control_loop_active
    assert not any(m.status or m.report for m in robot.bus.motors)


def test_rs_uses_register_for_first_command_with_ordinary_status_lag():
    robot = _OfflineArm("rs", cases("rs")[1].start)
    ctrl = RebotArmEndPose(robot)
    motor = robot.bus.motors[2]
    motor.robstride_get_param_f32_host_id = lambda *args: motor._position() + .002
    clock = SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: None)
    with patch("reBotArm_control_py.actuator.rebotarm.time", clock):
        ctrl.start()
        robot.step()
        assert robot.sim.reference[2] == pytest.approx(cases("rs")[1].start[2] + .002)
        ctrl.end(home=False)


@pytest.mark.parametrize("variant", ["rs", "dm"])
def test_estop_discards_old_writer_without_requiring_reconnect(variant):
    robot = _OfflineArm(variant, cases(variant)[1].start)
    ctrl = RebotArmEndPose(robot)
    clock = SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: None)
    with patch("reBotArm_control_py.actuator.rebotarm.time", clock):
        ctrl.start()
        robot.step()
        robot.estop()
        with patch.object(robot, "_ctrl_thread", threading.current_thread()):
            with pytest.raises(RuntimeError, match="Stopped control loop"):
                robot.arm.send_mit(np.zeros(6))
            with pytest.raises(RuntimeError, match="Stopped control loop"):
                robot.arm.send_pos_vel(np.zeros(6))
        assert not robot.bus.packets and not any(m.status for m in robot.bus.motors)
        assert robot._connected
        robot.arm.enable(strict=True)
        assert all(m.status for m in robot.bus.motors[:6])
        ctrl.end(home=False)


@pytest.mark.parametrize("variant,kind,rate", [("rs", "orbit", 250), ("dm", "rectangle", 200)])
def test_shape_runner_on_seven_fake_motors_from_actual_feedback(variant, kind, rate):
    from example.b601_drawing import DrawingController, execute, options
    from example.b601_paths import orbit_steps, rectangle_steps
    q = np.deg2rad([0., 80., 75., 0., 0., 0.]) * (1. if variant == "rs" else -1.)
    robot = _OfflineArm(variant, q, rate=rate)
    ctrl = DrawingController(robot)
    ctrl.advance = robot.step
    factory = orbit_steps if kind == "orbit" else rectangle_steps
    params = ["--loops", "1", "--radius", ".02"] if kind == "orbit" else ["--width", ".06", "--height", ".04"]
    args = options(kind, ["--arm", variant, *params])
    # Inject the preconstructed mock transport. Exercise the takeover
    # branch with a nonzero start without going through a device CLI.
    args.real = True
    log = io.StringIO()
    clock = SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: None)
    with patch("reBotArm_control_py.actuator.rebotarm.time", clock):
        execute(ctrl, args, factory, None, log)
    log.seek(0)
    rows = list(csv.DictReader(log))
    np.testing.assert_allclose([float(rows[0][f"q_ref_{i}"]) for i in range(1, 7)], q)
    assert "sim_q_1" not in rows[0]
    assert rows[10]["tau_6"] and rows[10]["dq_6"] and float(rows[10]["age_ms"]) >= 2.
    assert {float(r["rate_hz"]) for r in rows} == {rate}
    assert any(r["shape_mm"] for r in rows) and any(r["step"] == "HOME" for r in rows)
    assert all(m.writes == robot.sim.writes > 0 for m in robot.bus.motors)
    assert not any(m.status or m.report for m in robot.bus.motors)
    assert not robot.control_loop_active and np.max(abs(robot.sim.data.qpos)) < .01
