#!/usr/bin/env python3
"""案例 9 · RS 六轴使用 PolicyIK 柔顺拖动，优先加载本机辨识和调参。

    uv run python example/9_gravity_compensation.py

默认连接真机并使能。加 --check-only 仅离线核对模型、控制频率和零位重力。
"""
from pathlib import Path
import select
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from example import b601_guidance
from reBotArm_control_py.actuator import RebotArm, load_gravity_compensation_config
from reBotArm_control_py.controllers import GravityCompensation
from reBotArm_control_py.controllers.hand_guiding import GuideSupport, PolicyIKHandGuiding

LOG_DIR = Path(__file__).resolve().parents[1] / "logs/b601_gravity"

# Keep the original single-motor test switch. Never enable the whole arm for a subset.
ENABLED_JOINTS: list[str] = []  # 例如 ["joint1"] 仅用原 basic 模式测试该轴


def make_controller():
    if not ENABLED_JOINTS:
        ctrl = b601_guidance.make_guided(PolicyIKHandGuiding)
        if ctrl is not None:
            return ctrl

    cfg = load_gravity_compensation_config("basic")
    print(f"原版重力补偿 basic · 使能关节 {ENABLED_JOINTS or '全部'}", flush=True)
    return GravityCompensation(
        RebotArm(), kp=float(cfg.get("kp", 15.)), kd=float(cfg.get("kd", 2.5)),
        tau_scale=cfg.get("tau_scale", 1.),
        transition_duration=float(cfg.get("transition_duration", .5)),
        enabled_joints=ENABLED_JOINTS, log_every=int(cfg.get("log_every", 20)),
    )


def interact(ctrl):
    ctrl.set_hand_guiding(True)
    print("手动拖动 · tau 看力矩 · hold 保持 · guide 拖动 · q 或 Ctrl+C 尝试回零", flush=True)
    last_support = None
    while True:
        ctrl.check_operator_session()
        reason = ctrl.support_reason
        if reason != last_support:
            print(f"{reason}，已撤掉位置跟随，仅重力支撑和阻尼，请托稳。" if reason
                  else "已恢复柔顺拖动。", flush=True)
            last_support = reason
        if not select.select([sys.stdin], [], [], .25)[0]:
            continue
        line = sys.stdin.readline()
        cmd = line.strip().lower()
        if not line or cmd in {"q", "quit", "exit"}:
            return cmd or "EOF"
        if cmd == "tau":
            b601_guidance.show_torque(ctrl.get_gravity_torques())
        elif cmd in {"hold", "guide"}:
            try:
                ctrl.set_hand_guiding(cmd == "guide")
            except GuideSupport as exc:
                print(f"未切换到保持，{exc}。请继续承托。", flush=True)
            else:
                if not ctrl.support_reason:
                    print("手动拖动" if cmd == "guide" else "按实测姿态保持", flush=True)
        elif cmd:
            print("请输入 tau、hold、guide 或 q", flush=True)


def run_guided(ctrl):
    b601_guidance.run_guided(ctrl, interact, LOG_DIR, 9)


def main(argv=()):
    return b601_guidance.main(argv, __doc__, make_controller, run_guided)


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        print("已中断，未确认回零。", file=sys.stderr)
        raise SystemExit(130)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"未完成，{exc}", file=sys.stderr)
        raise SystemExit(1)
