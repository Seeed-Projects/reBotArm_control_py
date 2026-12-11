"""Local RS tuning window. Only the controller process communicates with the arm."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np


@dataclass
class Tuning:
    stiffness: np.ndarray
    gains: np.ndarray
    ratio: float
    joint_k: float
    joint_d: float
    torque_limit: float

    def fields(self):
        return [*self.stiffness, *self.gains, self.ratio, self.joint_k, self.joint_d, self.torque_limit]

    @classmethod
    def parse(cls, values, ceiling):
        values = np.asarray(values, dtype=float)
        if values.shape != (16,) or not np.all(np.isfinite(values)):
            raise ValueError("请输入 16 个有限数值")
        if not 0 < values[15] <= ceiling[15]:
            raise ValueError(f"附加力矩限幅须大于 0 且不超过 {ceiling[15]:g} N·m")
        invalid = np.flatnonzero((values < 0) | (values > ceiling))
        if invalid.size:
            axis = ("X", "Y", "Z", "Rx", "Ry", "Rz")
            labels = [*(f"末端刚度 {a}" for a in axis), *(f"固定阻尼 {a}" for a in axis),
                      "阻尼比", "关节刚度", "关节阻尼"]
            i = invalid[0]
            raise ValueError(f"{labels[i]} 可调范围为 0 至 {ceiling[i]:g}")
        if not np.any(values[:6]) or not np.any(values[6:12]) or values[12] <= 0:
            raise ValueError("刚度和阻尼各需至少一个正值，阻尼比须大于零")
        return cls(values[:6], values[6:12], *values[12:])

    def blend(self, target, fraction):
        def mix(start, end):
            return start + fraction * (end - start)
        return Tuning(mix(self.stiffness, target.stiffness), mix(self.gains, target.gains),
                      mix(self.ratio, target.ratio), mix(self.joint_k, target.joint_k),
                      mix(self.joint_d, target.joint_d), mix(self.torque_limit, target.torque_limit))


class Panel:
    def __init__(self, channel):
        self.channel = channel

    def read(self):
        try:
            packet = self.channel.recv(16384)
        except BlockingIOError:
            return None
        if not packet:
            raise ConnectionError("调参窗口已关闭")
        return json.loads(packet)

    def send(self, packet):
        self.channel.send(json.dumps(packet, allow_nan=False).encode())

    def publish(self, **state):
        try:
            self.send(state)
        except BlockingIOError:
            pass  # A slow display may skip a frame. Never wait in the motor loop.


@contextmanager
def open_panel(initial, ceiling, mode, joint_enabled, *, joint_toggle=True):
    parent, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with parent, child:
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(child.fileno())],
                                pass_fds=(child.fileno(),), start_new_session=True)
        child.close()
        panel = Panel(parent)
        try:
            parent.settimeout(10.)
            panel.send(dict(initial=initial.fields(), ceiling=ceiling.tolist(), mode=mode,
                            joints=joint_enabled, joint_toggle=joint_toggle))
            try:
                ready = panel.read()
            except OSError as exc:
                raise RuntimeError("无法打开调参窗口，请检查图形桌面和 tkinter") from exc
            if ready != "ready":
                raise RuntimeError("调参窗口未就绪")
            parent.setblocking(False)
            yield panel
        finally:
            parent.close()
            try:
                proc.wait(timeout=1.)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait()


def window(channel):
    import tkinter as tk
    from tkinter import ttk

    link = Panel(channel)
    config = link.read()
    root = tk.Tk()
    root.title("RS 机械臂 · 阻抗调参")
    frame = ttk.Frame(root, padding=18)
    frame.grid(sticky="nsew")
    root.columnconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    status = tk.StringVar(value="等待手动拖动就绪")
    telemetry = tk.StringVar(value=f"附加关节力矩上限 {config['initial'][15]:g} N·m")
    ttk.Label(frame, textvariable=status, font=("Sans", 15, "bold")).grid(sticky="w")
    ttk.Label(frame, textvariable=telemetry).grid(sticky="w", pady=(4, 12))
    form = ttk.LabelFrame(frame, text="参数", padding=8)
    form.grid(sticky="ew")
    mode = tk.StringVar(value=config["mode"])
    ttk.Label(form, text="阻尼模式").grid(row=0, column=0, sticky="w")
    ttk.Combobox(form, textvariable=mode, values=("fixed", "mass"), state="readonly",
                 width=8).grid(row=0, column=1, sticky="w")
    for col, axis in enumerate(("X", "Y", "Z", "Rx", "Ry", "Rz"), 1):
        ttk.Label(form, text=axis).grid(row=1, column=col)
    entries = []
    for i, initial in enumerate(config["initial"]):
        value = tk.StringVar(value=str(initial))
        entries.append(value)
        if i < 12:
            row, col = 2 + i // 6, 1 + i % 6
        else:
            row, col = 4 + i - 12, 1
        field = ttk.Entry(form, textvariable=value, width=7)
        field.grid(row=row, column=col, padx=2, pady=3)
        if i in (13, 14) and not config["joint_toggle"]:
            field.state(["disabled"])
    for row, label in enumerate(("末端刚度", "固定阻尼", "mass 阻尼比", "关节刚度", "关节阻尼", "附加力矩限幅"), 2):
        ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8))
    ttk.Label(form, text=f"N·m / 关节，最高 {config['ceiling'][15]:g}").grid(
        row=7, column=2, columnspan=5, sticky="w")
    ttk.Label(form, text="刚度单位为 N/m、N·m/rad；阻尼单位为 N·s/m、N·m·s/rad。").grid(
        row=8, column=0, columnspan=7, sticky="w", pady=(4, 0))
    live = tk.StringVar(value="等待控制器反馈")
    ttk.Label(frame, textvariable=live, justify="left").grid(sticky="w", pady=10)
    note = tk.StringVar(value="停稳后应用参数。关闭窗口将请求回零退出。")
    actions = ttk.Frame(frame)
    actions.grid(sticky="ew")
    serial = 0
    pending = 0
    buttons = []

    def submit(action):
        nonlocal serial, pending
        packet = {"action": action}
        if action == "apply":
            try:
                values = [float(v.get()) for v in entries]
                Tuning.parse(values, config["ceiling"])
            except (ValueError, OverflowError) as exc:
                note.set(f"未应用 · {exc}")
                return
            packet.update(values=values, mode=mode.get())
        serial += 1
        try:
            link.send(dict(packet, id=serial))
        except (OSError, ValueError) as exc:
            note.set(f"发送失败 · {exc}")
            return
        pending = serial
        for button in buttons:
            button.state(["disabled"])
        note.set("等待控制器确认")

    for col, (label, action) in enumerate((("应用参数", "apply"), ("标记松手", "release"))):
        button = ttk.Button(actions, text=label, command=lambda a=action: submit(a))
        button.grid(row=0, column=col, padx=(0, 8))
        button.state(["disabled"])
        buttons.append(button)
    joint_action = tk.StringVar(value="关闭六轴关节弹簧" if config["joints"] else "开启六轴关节弹簧")
    if config["joint_toggle"]:
        joint_button = ttk.Button(actions, textvariable=joint_action, command=lambda: submit("toggle_joints"))
        joint_button.grid(row=0, column=2, padx=(0, 8))
        joint_button.state(["disabled"])
        buttons.append(joint_button)
    ttk.Button(actions, text="回零并退出", command=root.destroy).grid(row=0, column=3)
    ttk.Label(frame, textvariable=note).grid(sticky="w", pady=(8, 0))

    def fmt(values):
        return "  ".join(f"{value:.3g}" for value in values)

    def refresh():
        nonlocal pending
        latest = None
        try:
            while True:
                state = link.read()
                if state is None:
                    break
                latest = state
        except OSError:
            root.destroy()
            return
        if latest and "phase" in latest:
            status.set(latest["phase"])
            telemetry.set("")
            live.set("")
            note.set("请为回零留出空间，并准备好零位支撑。")
            for button in buttons:
                button.state(["disabled"])
        elif latest:
            s = latest
            status.set(f"{s['state']}    ·    {s['mode']} 阻尼")
            feedback = s["joint3_feedback"]
            feedback_text = "无有效值" if feedback is None else f"{feedback:+.2f} N·m"
            p = s["values"]
            telemetry.set(f"位置偏差 {s['mm']:.1f} mm    姿态偏差 {s['deg']:.2f}°    "
                          f"速度 {s['speed']:.3f} m/s\n附加力矩 {s['torque']:.3f} / {p[15]:.3f} N·m"
                          + ("    已达限幅" if s['limited'] else "")
                          + f"\njoint3 总指令 {s['joint3_command']:+.2f} N·m    驱动反馈 {feedback_text}")
            summary = (f"生效末端刚度   {fmt(p[:6])}\n生效末端阻尼   {fmt(s['active_d'])}\n"
                       f"mass 阻尼比 {p[12]:.3g}")
            if config["joint_toggle"]:
                joint_action.set("关闭六轴关节弹簧" if s["joints"] else "开启六轴关节弹簧")
                weight = s["joint_weight"]
                summary += f"    生效关节刚度 {p[13]*weight:.3g}    关节阻尼 {p[14]*weight:.3g}"
            live.set(summary)
            if pending and s["ack"] >= pending:
                pending = 0
                note.set(s["message"])
            if not pending:
                for button in buttons:
                    button.state(["!disabled"] if s["state"] == "ON" else ["disabled"])
        root.after(80, refresh)

    root.update_idletasks()
    link.send("ready")
    channel.setblocking(False)
    root.after(80, refresh)
    root.mainloop()


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        window(channel)
