"""Raw joint commands for examples 3 and 4. All writes stay on the SDK servo."""
import numpy as np


def _interact(rebotarm, target_pos):
    n_arm = rebotarm.arm.num_joints
    n_gripper = rebotarm.gripper.num_joints
    n_total = n_arm + n_gripper
    print(f"关节数 / Joint count: {n_total} (arm={n_arm}, gripper={n_gripper}) | {rebotarm.rate}Hz")
    accepted_lengths = (n_arm, n_total) if n_gripper else (n_total,)
    accepted_hint = " 或 ".join(str(n) for n in accepted_lengths)
    print(f"命令 / Command: {accepted_hint}个角度(度)  q 或 Ctrl+C 退出/exit  state查看状态/state\n")

    while True:
        try:
            line = input("> ").split("#", 1)[0].strip()
        except EOFError:
            return "EOF"

        if not line:
            continue
        if line.lower() in ("q", "quit", "exit"):
            return line.lower()

        if line.lower() == "state":
            pos = rebotarm.get_positions()
            print(f"  pos (deg): {[f'{x:+.2f}' for x in np.degrees(pos)]}")
            continue

        tokens = line.split()
        if len(tokens) not in accepted_lengths:
            print(f"需要 {accepted_hint} 个值（{n_arm} 关节 + {n_gripper} 夹爪）")
            print(f"Need {accepted_hint} values ({n_arm} joints + {n_gripper} gripper)")
            continue

        try:
            pos_deg = [float(x) for x in tokens]
        except ValueError:
            print("输入必须是数字 / Values must be numbers")
            continue
        if not np.all(np.isfinite(pos_deg)):
            print("输入必须是有限数字 / Values must be finite numbers")
            continue

        target_pos[:len(pos_deg)] = np.radians(pos_deg)
        print(f"  -> {[f'{x:+.1f}' for x in pos_deg]}")


def run(robot, *, mit):
    parking = None
    if getattr(robot, "end_effector_frame", None) == "gripper_end":
        from example import b601_exit
        from example.b601_joint_return import JointReturn

        parking = JointReturn(robot, mit=mit)
        print("RS 关节控制 · q 或 Ctrl+C 将尝试回零，请提前清空回程并备好零位承托。", flush=True)
    if mit:
        print(f"配置 / Config: {robot.hardware_yaml}")
    command = error = None
    robot.connect()
    try:
        for group in ([robot.arm, robot.gripper] if robot.has_gripper else [robot.arm]):
            configured = group.mode_mit() if mit else group.mode_pos_vel()
            if not configured:
                raise RuntimeError("切换电机控制模式失败")
        robot.enable_all()
        if parking is None:
            target = robot.get_positions().copy()
        else:
            target = robot.arm.read_hold_positions(require_enabled=True)
            if robot.has_gripper:
                target = np.r_[target, robot.gripper.read_hold_positions(require_enabled=True)]

        def write(r, dt):
            if parking is not None and parking.tick(dt):
                return
            arm = r.arm.num_joints
            if mit:
                r.arm.send_mit(target[:arm], strict=True)
                if r.has_gripper:
                    r.gripper.send_mit(target[arm:], strict=True)
            else:
                r.arm.send_pos_vel(target[:arm], strict=True)
                if r.has_gripper:
                    r.gripper.send_pos_vel(target[arm:], strict=True)

        robot.start_control_loop(write)
        try:
            command = _interact(robot, target)
        except KeyboardInterrupt:
            command = "Ctrl+C"
        if parking is not None:
            print("正在按实测姿态接管并尝试回零。", flush=True)
            b601_exit.park_after_command(parking)
            print("已确认六轴回零。", flush=True)
    except BaseException as exc:
        error = str(exc) or type(exc).__name__
        raise
    finally:
        if parking is None:
            robot.disconnect()
        else:
            with b601_exit._defer_interrupt():
                robot.disconnect()
            b601_exit.record_return(parking, 3 if mit else 4, command, error,
                                    home=parking.last_home.report() if parking.last_home else None)
