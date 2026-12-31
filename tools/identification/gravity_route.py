"""Bounded multi-pose and bidirectional routes for gravity surveys."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import select
import sys

import numpy as np
import pinocchio as pin

from tools.diagnostics import torque_diagnostics as diag
from reBotArm_control_py.trajectory.sampler import TrajProfile, _apply_profile


# J2, J3, J4 in RS degrees. DM's pitch axes have the opposite sign.
PITCH_DEG = {"middle": (10, 25, 0), "reach": (30, 30, 0),
             "wrist_up": (30, 30, 12), "wrist_down": (30, 30, -10)}
MAX_SPEED = np.deg2rad(8.)
RAMP_S = 1.5
SETTLE_S = 3.
ARRIVAL_RAD = np.deg2rad(1.)
RETURN_CAP_RAD = np.deg2rad(1.5)
RETURN_HOLD_S = .5


@dataclass
class Target:
    phase: str
    pose: str
    position: np.ndarray
    gain: float = 1.
    done: bool = False


def blend(progress):
    return _apply_profile(progress, TrajProfile.MIN_JERK, 0.)


def travel_time(a, b):
    # Max derivative of the quintic blend is 1.875.
    return max(1.5, 1.875 * np.max(np.abs(b - a)) / MAX_SPEED)


def collision_checker(urdf):
    # Use the full gripper geometry even for the reduced RS dynamics model.
    path = (Path(__file__).resolve().parents[2] / urdf).resolve()
    robot = diag.load_robot_model(str(path))
    geom = pin.buildGeomFromUrdf(robot, str(path), pin.GeometryType.COLLISION,
                                 package_dirs=[str(path.parent)])
    if not geom.ngeoms:
        raise RuntimeError("URDF 缺少碰撞几何")
    for i, a in enumerate(geom.geometryObjects):
        for j in range(i + 1, geom.ngeoms):
            b = geom.geometryObjects[j]
            u, v = a.parentJoint, b.parentJoint
            # Ignore rigid assemblies, adjacent links and finger-to-finger contact.
            if u == v or robot.parents[u] == v or robot.parents[v] == u or min(u, v) > 6:
                continue
            geom.addCollisionPair(pin.CollisionPair(i, j))
    data, geometry = robot.createData(), pin.GeometryData(geom)

    def check(q):
        if pin.computeCollisions(robot, data, geom, geometry, diag.pad_q_for_model(robot, q), True):
            pair = geom.collisionPairs[geometry.collisionPairIndex]
            names = [geom.geometryObjects[k].name for k in (pair.first, pair.second)]
            raise RuntimeError(f"预览发现自碰撞 · {names}")

    return check


def terminal_stop():
    if select.select([sys.stdin], [], [], 0)[0]:
        line = sys.stdin.readline()
        if not line:
            raise KeyboardInterrupt
        return line.strip().lower() == "q"
    return False


class SurveyRoute:
    def __init__(self, hardware, cfg, joints, model, duration, count):
        self.model = model
        self.cfg = cfg
        self.sign = 1 if hardware == "rs" else -1
        self.duration = duration
        self.names = ["near_zero", *PITCH_DEG][:count]
        self.trials = {name: {} for name in self.names}
        self.kp = np.array([j.kp for j in joints])
        self.kd = np.array([j.kd for j in joints])
        if not np.all(np.isfinite([self.kp, self.kd])) or min(self.kp) <= 0 or min(self.kd) <= 0:
            raise ValueError("自动采集需要六轴有效的 MIT 保持增益")
        self.window = deque()
        self.previous = None
        self.cancelled = False
        self.loaded_start = None
        self.return_offset = False
        self.return_window = deque()

    def build_stops(self, start):
        self.poses = {"near_zero": start}
        for name in self.names[1:]:
            self.poses[name] = self.sign * np.deg2rad([0., *PITCH_DEG[name], 0., 0.])
        # Retrace through reach and middle, without revisiting the opposite wrist tilt.
        back = [name for name in ("reach", "middle", "near_zero")
                if name in self.poses and name != self.names[-1]]
        self.stops = [(name, False) for name in self.names] + [(name, True) for name in back]

    def plan(self, initial):
        diag.check_pose(initial, self.model)
        diag.check_displacement(initial, np.zeros(6), 5., "自动采集要求接近支撑零位，起始")
        start = np.clip(initial, self.model.lowerPositionLimit[:6], self.model.upperPositionLimit[:6])
        self.build_stops(start)
        check = collision_checker(self.cfg["urdf_path"])
        data = self.model.createData()
        frame = self.model.getFrameId(self.cfg["end_effector_frame"])
        origin = start
        print("自动路径 · 六轴目标角度 (°) · 末端 XYZ (mm) · 重力前馈 (N·m)")
        for name, returning in self.stops:
            dest = self.poses[name]
            # Quintic interpolation follows the same straight joint-space segment.
            n = max(1, int(np.ceil(np.max(np.abs(np.degrees(dest - origin))))))
            for q in np.linspace(origin, dest, n + 1):
                self.check_target(q)
                check(q)
                torque = diag.gravity_command(self.cfg, self.model, data, q)
            padded = diag.pad_q_for_model(self.model, dest)
            pin.framesForwardKinematics(self.model, data, padded)
            xyz = data.oMf[frame].translation * 1000
            label = "返回" if returning else ("采集" if name in self.trials else "途经")
            print(label, name, np.round(np.degrees(dest), 2),
                  np.round(xyz, 1), np.round(torque, 2))
            origin = dest
        print("仅检查关节目标、模型重力和离散自碰撞。未检测周围障碍、支架或线缆。")

    def prepare(self, initial):
        self.plan(initial)
        print("空夹爪，起点需有固定承托，运动范围内不得有人或障碍。异常可直接失能，须有独立防坠措施。")
        print("输入 q 回车可提前返回起点。Ctrl+C 中止并直接请求失能。")
        if input("确认路径净空、急停就绪，输入 START 再回车启动：").strip() != "START":
            raise RuntimeError("已取消，未使能")
        self.index = 0
        self.phase = "ramp_up"
        self.since = 0.
        self.still_since = None
        self.last = Target("ramp_up", "near_zero", self.poses["near_zero"], 0.)
        self.unload_gain = 1.

    def request_return(self, elapsed):
        # Reverse only the part already commanded, never jump to an unreached goal.
        if self.stops[self.index][1] or self.phase == "ramp_down":
            return
        self.cancelled = True
        self.since = elapsed
        self.still_since = None
        self.window.clear()
        if self.index == 0:
            self.phase = "ramp_down"
            self.unload_gain = self.last.gain
        else:
            self.poses["turn"] = self.last.position
            # names contains only the outbound path, never the repeated visits.
            self.stops = [("turn", True)] + [(p, True) for p in reversed(self.names[:self.index])]
            self.index = 1
            self.phase = "return"
        print("已取消后续测点，返回起点卸力。", flush=True)

    def check_target(self, q):
        if not np.all(np.isfinite(q) & (q >= self.model.lowerPositionLimit[:6])
                      & (q <= self.model.upperPositionLimit[:6])):
            raise RuntimeError("自动轨迹目标超出关节范围")

    def check_effort(self, target, q, commands, rows):
        self.check_target(target.position)
        velocity = np.array([row["reported_velocity_rad_s"] for row in rows])
        estimate = commands + target.gain * (self.kp * (target.position - q) - self.kd * velocity)
        if not np.all(np.isfinite(estimate) & (np.abs(estimate) <= self.model.effortLimit[:6])):
            raise RuntimeError("估算 MIT 合力矩超出模型范围")

    def stable(self, elapsed, q, dest):
        self.window.append((elapsed, q))
        cutoff = elapsed - diag.STILL_WINDOW_S
        while len(self.window) > 1 and self.window[1][0] <= cutoff:
            self.window.popleft()
        return (self.window[0][0] <= cutoff
                and np.max(np.abs(q - dest)) <= ARRIVAL_RAD
                and np.max(np.ptp([p for _, p in self.window], axis=0)) <= diag.STILL_SPAN_RAD)

    def settled_at_loaded_start(self, elapsed, q, dest):
        # The initial target is measured with drives disabled. Compare the same
        # gains and load on return, without moving the commanded support point.
        if self.loaded_start is None:
            return False
        self.return_window.append((elapsed, q))
        cutoff = elapsed - RETURN_HOLD_S
        while len(self.return_window) > 1 and self.return_window[1][0] <= cutoff:
            self.return_window.popleft()
        if self.return_window[0][0] > cutoff:
            return False
        recent = np.array([p for _, p in self.return_window])
        return (np.max(np.abs(recent - dest)) <= RETURN_CAP_RAD
                and np.max(np.abs(recent - self.loaded_start)) <= ARRIVAL_RAD
                and np.max(np.ptp(recent, axis=0)) <= diag.STILL_SPAN_RAD)

    def step(self, elapsed, q):
        if terminal_stop():
            self.request_return(elapsed)
        if self.previous is not None:
            stamp, prior = self.previous
            dt = elapsed - stamp
            if not 0 < dt <= diag.MAX_GAP:
                raise RuntimeError("自动采样超时")
            if np.max(np.abs(q - prior)) > .6 * dt + np.deg2rad(.1):
                raise RuntimeError("实测关节移动过快或反馈跳变")
        self.previous = elapsed, q
        name, returning = self.stops[self.index]
        dest = self.poses[name]
        age = elapsed - self.since
        target = Target(self.phase, name, dest)
        if self.phase == "ramp_up":
            target.gain = blend(age / RAMP_S)
            if age >= RAMP_S:
                self.phase, self.since = "settling", elapsed
        elif self.phase in ("move", "return"):
            origin = self.poses[self.stops[self.index - 1][0]]
            u = age / travel_time(origin, dest)
            target.position = origin + blend(u) * (dest - origin)
            if u >= 1.:
                target.position = dest
                self.phase, self.since = "settling", elapsed
        elif self.phase == "settling":
            final = returning and name == "near_zero" and self.index == len(self.stops) - 1
            loaded_ok = final and self.settled_at_loaded_start(elapsed, q, dest)
            measured = not returning and name in self.trials
            required = self.duration if measured else RETURN_HOLD_S
            if self.stable(elapsed, q, dest):
                if self.still_since is None:
                    self.still_since = elapsed
                target.phase = "return_hold" if returning else ("hold" if measured else "waypoint")
                if elapsed - self.still_since >= required:
                    if self.index == 0 and name == "near_zero" and not returning:
                        self.loaded_start = np.median([p for _, p in self.window], axis=0)
                    self.window.clear()
                    self.still_since = None
                    self.since = elapsed
                    if self.index + 1 == len(self.stops):
                        self.phase = "ramp_down"
                    else:
                        self.index += 1
                        next_name, back = self.stops[self.index]
                        self.phase = "return" if back else "move"
                        print("返回" if back else "前往", next_name, flush=True)
            else:
                self.still_since = None
            if age > required + SETTLE_S and self.phase == "settling":
                delta = np.degrees(q - dest)
                i = np.argmax(abs(delta))
                span = np.degrees(np.ptp([p for _, p in self.window], axis=0))
                details = (f"J{i+1} 目标 {np.degrees(dest[i]):+.3f}°，实测 {np.degrees(q[i]):+.3f}°，"
                           f"误差 {delta[i]:+.3f}°，最大峰峰值 J{span.argmax()+1} {max(span):.3f}°")
                if loaded_ok:
                    self.return_offset = True
                    target.phase = "return_offset"
                    self.phase, self.since = "ramp_down", elapsed
                    print(f"返回起点有偏差，已在带载起点附近停稳，开始渐卸 · {details}", flush=True)
                elif returning:
                    raise RuntimeError(f"返回 {name} 到位超时 · {details}")
                else:
                    print(f"{name} 未持续稳定，结束采集 · {details}", flush=True)
                    self.request_return(elapsed)
        elif self.phase == "ramp_down":
            target.gain = self.unload_gain * (1. - blend(age / RAMP_S))
            target.done = age >= RAMP_S
        diag.check_displacement(q, target.position, 3., "自动轨迹跟踪偏差")
        self.last = target
        return target


class BidirectionalRoute(SurveyRoute):
    """Repeat a single-axis approach to one common pose from either side."""

    def __init__(self, hardware, cfg, joints, model, duration, pose, joint, repeats):
        super().__init__(hardware, cfg, joints, model, duration, 2 if pose == "middle" else 3)
        self.trials = {}
        self.joint = joint
        self.pose = pose
        self.repeats = repeats

    def build_stops(self, start):
        super().build_stops(start)
        center = self.poses[self.pose]
        visits = []
        # Direction refers to increasing/decreasing encoder angle on both models.
        sides = (("inc", -5.), ("dec", 5.))
        for repeat in range(1, self.repeats + 1):
            # Swap the order in even pairs to reduce bias from gradual drift.
            for direction, offset in (sides if repeat % 2 else reversed(sides)):
                name = f"{direction}_{repeat:02d}"
                via = f"via_{name}"
                self.poses[via] = center.copy()
                self.poses[via][self.joint - 1] += np.deg2rad(offset)
                self.poses[name] = center
                self.trials[name] = dict(center=self.pose, approach_joint=f"joint{self.joint}",
                                         repeat=repeat, direction=direction, offset_deg=offset)
                visits.extend([(via, False), (name, False)])
        n = len(self.names)
        self.stops[n:n] = visits
        print(f"双向重复 · {self.pose} · J{self.joint} · 每侧 {self.repeats} 次 · "
              "inc 从目标 −5° 递增接近，dec 从目标 +5° 递减接近")
