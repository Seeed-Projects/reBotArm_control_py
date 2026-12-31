"""Operator cancellation and HOME recovery for the local B601 examples."""
from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import select
import signal
import sys
import threading
import time

from reBotArm_control_py.controllers.measured_motion import HomeUnconfirmed


@contextmanager
def _defer_interrupt():
    """Finish the short hold handshake or disconnect even on a repeated Ctrl+C."""
    seen = False

    def record(*_):
        nonlocal seen
        seen = True

    main = threading.current_thread() is threading.main_thread()
    if main:
        previous = signal.signal(signal.SIGINT, record)
    try:
        yield
    finally:
        if main:
            signal.signal(signal.SIGINT, previous)
    if seen:
        raise KeyboardInterrupt


def disconnect(ctrl):
    # A second signal must not cut the final motor write or disable sequence short.
    with _defer_interrupt():
        ctrl.end(home=False)


def _retry(ctrl, *, support=False):
    wait_for_retry(ctrl.check_operator_session, support=support)


def wait_for_retry(service, *, support=False, poll_seconds=.25, notice=print):
    """No motion on EOF, unknown input, repeated interrupts or loss of the servo."""
    mode = "仍在柔顺支撑，请托稳机械臂" if support else "正在有力保持"
    notice(f"回零未确认，{mode}。清空回程后输入 q 重试，可靠承托后输入 disable 失能。", flush=True)
    stream = sys.stdin
    terminal = None
    try:
        if stream is None or not stream.isatty():
            try:
                stream = terminal = open("/dev/tty", encoding="utf-8")
            except OSError:
                stream = None
                notice(f"无交互终端，{mode}，请现场接管。", flush=True)
        while True:
            try:
                service()
                if stream is None:
                    time.sleep(poll_seconds)
                    continue
                if not select.select([stream], [], [], poll_seconds)[0]:
                    continue
                line = stream.readline()
                if not line:
                    stream = None
                    notice(f"终端已关闭，{mode}，请现场接管。", flush=True)
                    continue
                cmd = line.strip().lower()
                service()
                if cmd == "disable":
                    raise HomeUnconfirmed("已选择手动失能，回零未确认")
                if cmd in ("q", "retry"):
                    return
            except KeyboardInterrupt:
                pass
            notice(f"{mode}。清场后 q 重试，支撑好后 disable 失能。", flush=True)
    finally:
        if terminal is not None:
            terminal.close()


def operator_home(ctrl, *, cancelled=False, on_home=None):
    """Ctrl+C cancels the task, not the hardware safeguards or the final log."""
    interrupted = cancelled
    while True:
        try:
            if cancelled:
                if ctrl.last_error:
                    raise RuntimeError(ctrl.last_error)
                cancelled = False
                with _defer_interrupt():
                    ctrl.hold_for_operator()
                print("已取消剩余动作，按实测姿态保持，准备回零。", flush=True)
            if on_home is not None:
                on_home()
            ctrl.return_for_operator()
            break
        except (HomeUnconfirmed, KeyboardInterrupt) as exc:
            interrupted |= isinstance(exc, KeyboardInterrupt)
            ctrl.home_issue = str(exc) or "回零时收到 Ctrl+C"
            # A fault, stale feedback or an unsafe hold escapes directly to
            # disconnect. Only a verified live hold gets a recovery prompt.
            try:
                with _defer_interrupt():
                    ctrl.hold_for_operator()
            except KeyboardInterrupt:
                interrupted = True
            print(ctrl.home_issue, flush=True)
            _retry(ctrl)
    if interrupted:
        # In particular, never publish a partially acquired calibration.
        raise KeyboardInterrupt("任务已取消，六轴回零已确认")


def park_after_command(ctrl):
    """Cancel any target on the writer, including after a rejected plan.

    A planner rejection is not a servo fault. Both the hold and the new
    return still check the live session. Do not clear errors by hand.
    """
    try:
        with _defer_interrupt():
            ctrl.hold_for_operator()
    except KeyboardInterrupt:
        _retry(ctrl)
    try:
        operator_home(ctrl)
    except KeyboardInterrupt:
        if not ctrl.home_confirmed:
            raise


def record_return(ctrl, example, command, error, **extra):
    """Record console exits on disk only after the motor writer is disconnected."""
    now = datetime.now()
    label = {3: "mit3", 4: "posvel4", 7: "ik7", 8: "traj8"}[example]
    path = Path("logs/b601_shapes") / f"{now:%Y%m%d-%H%M%S-%f}-{label}.home.json"
    try:
        info = dict(time=now.isoformat(), exit_command=command,
                    home_confirmed=ctrl.home_confirmed, home_attempts=ctrl.home_attempts,
                    home_issue=ctrl.home_issue, error=error,
                    last_measured_rad=ctrl._last_q.tolist() if ctrl._last_q is not None else None, **extra)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        print(f"案例 {example} 退出记录 {path}", flush=True)
    except (OSError, TypeError, ValueError) as exc:
        print(f"退出记录未写入，{exc}", file=sys.stderr)
