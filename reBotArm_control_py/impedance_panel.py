"""Local arm tuning window. Only the controller process communicates with the arm."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import socket
import subprocess
import sys
from typing import NamedTuple

import numpy as np


class PanelText(NamedTuple):
    en: str
    zh: str


class TuningError(ValueError):
    def __init__(self, en, zh):
        super().__init__(zh)
        self.notice = PanelText(f"Not applied · {en}", f"未应用 · {zh}")


@dataclass
class Tuning:
    stiffness: np.ndarray | None
    gains: np.ndarray
    ratio: float
    joint_k: float
    joint_d: float
    torque_limit: float

    def fields(self):
        if self.stiffness is None:
            return [*self.gains, self.torque_limit]
        return [*self.stiffness, *self.gains, self.ratio, self.joint_k, self.joint_d, self.torque_limit]

    @classmethod
    def parse(cls, values, ceiling):
        values = np.asarray(values, dtype=float)
        size = len(ceiling)
        if size not in (7, 16) or values.shape != (size,) or not np.all(np.isfinite(values)):
            raise TuningError(f"Enter {size} finite numbers.", f"请输入 {size} 个有限数值")
        if not 0 < values[-1] <= ceiling[-1]:
            raise TuningError(f"Torque limit must be above 0 and at most {ceiling[-1]:g} N·m.",
                              f"附加力矩限幅须大于 0 且不超过 {ceiling[-1]:g} N·m")
        invalid = np.flatnonzero((values < 0) | (values > ceiling))
        if invalid.size:
            axis = ("X", "Y", "Z", "Rx", "Ry", "Rz")
            labels = [PanelText(f"Fixed damping {a}", f"固定阻尼 {a}") for a in axis]
            if size == 16:
                labels = [*(PanelText(f"Tool stiffness {a}", f"末端刚度 {a}") for a in axis), *labels,
                          PanelText("Damping ratio", "阻尼比"), PanelText("Joint stiffness", "关节刚度"),
                          PanelText("Joint damping", "关节阻尼")]
            i = invalid[0]
            raise TuningError(f"{labels[i].en} must be between 0 and {ceiling[i]:g}.",
                              f"{labels[i].zh} 可调范围为 0 至 {ceiling[i]:g}")
        if size == 7:
            if not np.any(values[:6]):
                raise TuningError("Enter at least one positive damping value.", "阻尼至少需要一个正值")
            return cls(None, values[:6], 0., 0., 0., values[-1])
        if not np.any(values[:6]) or not np.any(values[6:12]) or values[12] <= 0:
            raise TuningError("Use positive stiffness and damping on at least one axis each and a positive ratio.",
                              "刚度和阻尼各需至少一个正值，阻尼比须大于零")
        return cls(values[:6], values[6:12], *values[12:])

    def blend(self, target, fraction):
        def mix(start, end):
            return start + fraction * (end - start)
        stiffness = None if self.stiffness is None else mix(self.stiffness, target.stiffness)
        return Tuning(stiffness, mix(self.gains, target.gains),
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
def open_panel(initial, ceiling, mode, joint_enabled, *, joint_toggle=True, hardware="RS"):
    parent, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with parent, child:
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(child.fileno())],
                                pass_fds=(child.fileno(),), start_new_session=True)
        child.close()
        panel = Panel(parent)
        try:
            parent.settimeout(10.)
            panel.send(dict(hardware=hardware, initial=initial.fields(), ceiling=ceiling.tolist(), mode=mode,
                            damping_only=initial.stiffness is None, joints=joint_enabled,
                            joint_toggle=joint_toggle and initial.stiffness is not None))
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
    from tkinter import font, ttk

    link = Panel(channel)
    config = link.read()
    root = tk.Tk()
    # Small bitmap CJK fonts on X11 can render with overlapping strokes.
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont"):
        face = font.nametofont(name)
        if root.tk.call("tk", "windowingsystem") == "x11" and face.measure("中") < 16:
            face.configure(size=-16)
    damping_only = config["damping_only"]
    rs_guiding = config.get("hardware", "RS") == "RS"
    control = PanelText("Damping", "阻尼") if damping_only else PanelText("Impedance", "阻抗")
    modes = ("fixed", "mass")
    chinese = False
    captions = []
    latest = None
    notice = PanelText("", "")
    serial = pending = 0
    active = False

    def tr(en, zh):
        return zh if chinese else en

    def caption(widget, en, zh):
        captions.append((widget, PanelText(en, zh)))
        return widget

    frame = ttk.Frame(root, padding=16)
    frame.grid(sticky="nsew")
    root.columnconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1, minsize=680)
    header = ttk.Frame(frame)
    header.grid(sticky="ew")
    header.columnconfigure(0, weight=1)
    status = tk.StringVar()
    telemetry = tk.StringVar()
    live = tk.StringVar()
    note = tk.StringVar()
    heading = font.nametofont("TkHeadingFont").copy()
    heading.configure(size=12, weight="bold")
    ttk.Label(header, textvariable=status, font=heading, wraplength=530).grid(row=0, column=0, sticky="w")
    # Reserve the live rows while waiting for the first controller packet.
    line = font.nametofont("TkDefaultFont").metrics("linespace")
    header.rowconfigure(0, minsize=2 * heading.metrics("linespace") + 4)
    frame.rowconfigure(1, minsize=(3 if damping_only else 4) * line + 18)
    frame.rowconfigure(3, minsize=(2 if damping_only else 3) * line + 24)
    language = ttk.Button(header, width=9, command=lambda: toggle_language())
    language.grid(row=0, column=1, padx=(10, 0), sticky="ne")
    ttk.Label(frame, textvariable=telemetry).grid(sticky="w", pady=(4, 10))
    form = caption(ttk.LabelFrame(frame, padding=8), "Settings", "参数")
    form.grid(sticky="ew")
    labels = [PanelText("Fixed damping", "固定阻尼"), PanelText("Torque limit", "附加力矩限幅")]
    units = PanelText("Damping in N·s/m for X / Y / Z and N·m·s/rad for Rx / Ry / Rz.",
                      "X / Y / Z 阻尼单位为 N·s/m，Rx / Ry / Rz 为 N·m·s/rad。")
    if not damping_only:
        labels = [PanelText("Tool stiffness", "末端刚度"), labels[0], PanelText("Damping ratio", "等效质量阻尼比"),
                  PanelText("Joint stiffness", "关节刚度"), PanelText("Joint damping", "关节阻尼"), labels[1]]
        units = PanelText("Stiffness in N/m and N·m/rad. Damping in N·s/m and N·m·s/rad.",
                          "刚度单位为 N/m、N·m/rad，阻尼单位为 N·s/m、N·m·s/rad。")
        caption(ttk.Label(form), "Damping mode", "阻尼模式").grid(row=0, column=0, sticky="w")
        mode = ttk.Combobox(form, values=modes, state="readonly", width=14, font="TkDefaultFont")
        mode.current(modes.index(config["mode"]))
        mode.grid(row=0, column=1, columnspan=2, sticky="w")
    for col, axis in enumerate(("X", "Y", "Z", "Rx", "Ry", "Rz"), 1):
        ttk.Label(form, text=axis).grid(row=1, column=col)
        form.columnconfigure(col, weight=1)
    entries = []
    for i, initial in enumerate(config["initial"]):
        value = tk.StringVar(value=str(initial))
        entries.append(value)
        if damping_only or i < 12:
            row, col = 2 + i // 6, 1 + i % 6
        else:
            row, col = 4 + i - 12, 1
        field = ttk.Entry(form, textvariable=value, width=7)
        field.grid(row=row, column=col, padx=2, pady=3, sticky="ew")
        if i in (13, 14) and not config["joint_toggle"]:
            field.state(["disabled"])
    for row, label in enumerate(labels, 2):
        caption(ttk.Label(form), *label).grid(row=row, column=0, sticky="w", padx=(0, 8))
    limit = config["ceiling"][-1]
    caption(ttk.Label(form), f"N·m per joint, max {limit:g}", f"N·m / 关节，最高 {limit:g}").grid(
        row=1 + len(labels), column=2, columnspan=5, sticky="w")
    caption(ttk.Label(form), *units).grid(row=2 + len(labels), column=0, columnspan=7, sticky="w", pady=(4, 0))
    ttk.Label(frame, textvariable=live, justify="left").grid(sticky="w", pady=10)
    if rs_guiding:
        hint = (PanelText("Toggle damping while guiding. Stop before applying settings.",
                          "手拖中可开关阻尼。请停稳后应用参数。") if damping_only else
                PanelText("Enabling sets the current pose as the spring reference. Turn off and on to reset it.",
                          "开启时记录当前位置和姿态。要换弹簧点，先关闭再开启。"))
    else:
        hint = (PanelText("Stop before switching damping.", "停稳后切换阻尼。") if damping_only else
                PanelText("Stop before enabling impedance to set the current pose as the reference.",
                          "停稳后开启阻抗，当前位置和姿态将成为弹簧点。"))
    caption(ttk.Label(frame, wraplength=640), hint.en + "\nClosing this window requests a return home and exit.",
            hint.zh + "\n关闭窗口将请求回零退出。").grid(sticky="w", pady=(0, 8))
    actions = ttk.Frame(frame)
    actions.grid(sticky="ew")
    buttons = {}

    def show_notice(text):
        nonlocal notice
        notice = text
        note.set(tr(*notice))

    def submit(action):
        nonlocal serial, pending
        packet = {"action": action}
        if action == "apply":
            try:
                values = [float(v.get()) for v in entries]
                Tuning.parse(values, config["ceiling"])
            except TuningError as exc:
                show_notice(exc.notice)
                return
            except (ValueError, OverflowError):
                show_notice(PanelText("Not applied · Enter a number in every field.", "未应用 · 每个输入框都需要填写数值"))
                return
            packet.update(values=values, mode=config["mode"] if damping_only else modes[mode.current()])
        serial += 1
        try:
            link.send(dict(packet, id=serial))
        except (OSError, ValueError) as exc:
            show_notice(PanelText(f"Send failed · {exc}", f"发送失败 · {exc}"))
            return
        pending = serial
        for button in buttons.values():
            button.state(["disabled"])
        show_notice(PanelText("Waiting for controller confirmation", "等待控制器确认"))

    def switch():
        cancelling = latest and latest.get("resume_damping")
        submit("off" if active or cancelling else "on")

    buttons["switch"] = ttk.Button(actions, command=switch)
    buttons["apply"] = caption(ttk.Button(actions, command=lambda: submit("apply")), "Apply", "应用参数")
    if not damping_only:
        buttons["release"] = caption(ttk.Button(actions, command=lambda: submit("release")), "Mark release", "标记松手")
    if config["joint_toggle"]:
        buttons["toggle_joints"] = ttk.Button(actions, command=lambda: submit("toggle_joints"))
    for col, button in enumerate(buttons.values()):
        button.grid(row=0, column=col, padx=(0, 6), sticky="ew")
        button.state(["disabled"])
    caption(ttk.Button(actions, command=root.destroy), "Home and exit", "回零并退出").grid(row=0, column=len(buttons), sticky="ew")
    ttk.Label(frame, textvariable=note, wraplength=640).grid(sticky="w", pady=(8, 0))

    def fmt(values):
        return "  ".join(f"{value:.3g}" for value in values)

    def render():
        # Only render state here. An immediate language switch must not consume an
        # acknowledgement or overwrite edits in the form.
        s = latest
        buttons["switch"].configure(text=tr(("Disable " if active else "Enable ") + control.en.lower(),
                                            ("关闭" if active else "开启") + control.zh))
        if s and s.get("resume_damping"):
            buttons["switch"].configure(text=tr("Cancel resume", "取消自动恢复"))
        if config["joint_toggle"]:
            joints = s["joints"] if s and "joints" in s else config["joints"]
            buttons["toggle_joints"].configure(text=tr("Disable joint springs", "关闭六轴关节弹簧") if joints
                                               else tr("Enable joint springs", "开启六轴关节弹簧"))
        if s is None:
            status.set(tr("Starting\nWaiting for J3 and J4 to settle", "启动中\n等待 J3 和 J4 停稳"))
            telemetry.set(tr("Added torque limit per joint", "附加关节力矩上限") + f" {config['initial'][-1]:g} N·m")
            live.set(tr("Waiting for controller feedback", "等待控制器反馈"))
            return
        if "phase" in s:
            status.set(tr(s.get("phase_en", s["phase"]), s["phase"]))
            telemetry.set("")
            live.set("")
            return
        if s.get("boundary_axes"):
            axes = ", ".join(s["boundary_axes"])
            status.set(tr(f"{control.en} {s['state']}\nJoint limit protection on {axes}",
                          f"{control.zh} {s['state']}\n{axes} 边界保护"))
        elif active:
            damping = tr("fixed", "固定") if s["mode"] == "fixed" else tr("mass-based", "等效质量")
            title = tr(control.en, control.zh) + " ON"
            if s.get("cogging"):
                title += tr(" · Cogging", " · 齿槽补偿")
            if s.get("return_friction"):
                title += tr(" · Return friction", " · 回弹摩擦补偿")
            status.set(title + "\n" + tr(f"Gravity compensation + {damping} damping", f"重力补偿 + {damping}阻尼"))
        elif s.get("resume_damping"):
            status.set(tr("Boundary damping\nDamping resumes on return within limits",
                          "越界支撑与边界阻尼\n回到范围后立即恢复末端阻尼"))
        elif s["state"] == "OFF" and not s.get("base_damping", True):
            status.set(tr(f"{control.en} OFF\nGravity compensation only",
                          f"{control.zh} OFF\n仅重力补偿"))
        elif s["state"] == "OFF":
            status.set(tr(f"{control.en} OFF\nGravity compensation + J3/J4 damping",
                          f"{control.zh} OFF\n重力补偿 + J3/J4 基础阻尼"))
        else:
            status.set(tr("Outside limits\nGravity compensation + boundary damping", "越界支撑\n重力补偿 + 边界阻尼"))
        feedback = s["joint3_feedback"]
        feedback_text = tr("Unavailable", "无有效值") if feedback is None else f"{feedback:+.2f} N·m"
        p = s["values"]
        lines = [f"{tr('Linear speed', '线速度')} {s['speed']:.3f} m/s    {tr('Angular speed', '角速度')} {s['spin']:.3f} rad/s"]
        if not damping_only:
            lines.append(f"{tr('Position error', '位置偏差')} {s['mm']:.1f} mm    {tr('Orientation error', '姿态偏差')} {s['deg']:.2f}°"
                         if active else tr("Enable impedance to set the spring reference.", "开启阻抗时记录弹簧点"))
        lines.append(f"{tr('Added torque', '附加力矩')} {s['torque']:.3f} / {p[-1]:.3f} N·m"
                     + (tr("    Limit reached", "    已达限幅") if s["limited"] else ""))
        lines.append(f"{tr('J3 feedforward', 'J3 前馈指令')} {s['joint3_command']:+.2f} N·m    "
                     f"{tr('Drive feedback', '驱动反馈')} {feedback_text}")
        telemetry.set("\n".join(lines))
        setting = tr("Target damping", "设定末端阻尼") if damping_only else tr("Target stiffness", "设定末端刚度")
        summary = [f"{setting}   {fmt(p[:6])}", f"{tr('Cartesian damping', '笛卡尔阻尼')}   {fmt(s['active_d'])}"]
        if not damping_only:
            summary.append(f"{tr('Damping ratio', '等效质量阻尼比')} {p[12]:.3g}")
        if config["joint_toggle"]:
            weight = s["joint_weight"]
            extra_d = s.get("return_joint_d_peak")
            if extra_d is None:
                summary[-1] += (f"    {tr('Active joint stiffness', '生效关节刚度')} {p[13]*weight:.3g}"
                                f"    {tr('Joint damping', '关节阻尼')} {p[14]*weight:.3g}")
            else:
                summary[-1] += (f"    {tr('Joint base K', '关节基础刚度')} {p[13]*weight:.3g}"
                                f"    {tr('Base D', '基础阻尼')} {p[14]*weight:.3g}"
                                f"    {tr('Max extra D', '最大附加阻尼')} {extra_d:.3f}")
        live.set("\n".join(summary))

    def translate():
        hardware = config.get("hardware", "RS")
        root.title(tr(f"{hardware} · {control.en} tuning", f"{hardware} 机械臂 · {control.zh}调参"))
        language.configure(text=tr("中文", "English"))
        for widget, text in captions:
            widget.configure(text=tr(*text))
        if not damping_only:
            selected = mode.current()
            mode.configure(values=tr(("Fixed", "Mass-based"), ("固定", "等效质量")))
            mode.current(selected)
        note.set(tr(*notice))
        render()

    def toggle_language():
        nonlocal chinese
        chinese = not chinese
        translate()

    def refresh():
        nonlocal pending, active, latest, timer
        packet = None
        try:
            while True:
                state = link.read()
                if state is None:
                    break
                packet = state
        except OSError:
            root.destroy()
            return
        if packet:
            previous = latest
            latest = packet
            if "phase" in packet:
                show_notice(PanelText("Keep the return path clear and provide support at home.",
                                      "请为回零留出空间，并准备好零位支撑。"))
                for button in buttons.values():
                    button.state(["disabled"])
            else:
                was_resuming = bool(previous and previous.get("resume_damping"))
                active = packet["state"] == "ON"
                if pending and packet["ack"] >= pending:
                    pending = 0
                    show_notice(PanelText(packet.get("message_en", packet["message"]), packet["message"]))
                elif not pending and was_resuming != bool(packet.get("resume_damping")):
                    show_notice(PanelText("Damping resumed.", "已自动恢复阻尼。") if active else PanelText("", ""))
                elif (rs_guiding and not pending and previous
                      and previous.get("state") != packet["state"]):
                    # A terminal switch must also replace the previous button acknowledgement.
                    show_notice(PanelText(packet.get("message_en", ""), packet.get("message", "")))
                if not pending:
                    for action, button in buttons.items():
                        allowed = active or (packet["state"] == "OFF" and action in ("switch", "apply"))
                        if packet.get("boundary_axes") and action == "apply":
                            allowed = False
                        if packet.get("resume_damping"):
                            allowed = action == "switch"
                        button.state(["!disabled"] if allowed else ["disabled"])
            render()
        timer = root.after(80, refresh)

    translate()
    root.update_idletasks()
    # Keep the language and exit buttons in place when shorter captions replace English.
    for col in range(len(buttons) + 1):
        actions.columnconfigure(col, minsize=actions.grid_bbox(col, 0)[2] + 8)
    root.minsize(root.winfo_reqwidth(), root.winfo_reqheight())
    link.send("ready")
    channel.setblocking(False)
    timer = root.after(80, refresh)
    root.bind("<Destroy>", lambda event: root.after_cancel(timer) if event.widget is root else None)
    root.mainloop()


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        window(channel)
