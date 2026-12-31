"""Exercise the Tk panel over a local socket pair without starting a controller."""
import socket

import pytest

from reBotArm_control_py.impedance_panel import Panel, window


@pytest.mark.parametrize("damping_only", [True, False])
def test_language_switch_preserves_form_and_controller_state(monkeypatch, damping_only):
    tk = pytest.importorskip("tkinter")
    from tkinter import ttk

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk needs a display or Xvfb: {exc}")
    root.withdraw()
    monkeypatch.setattr(tk, "Tk", lambda: root)
    monkeypatch.setattr(root, "mainloop", lambda: None)
    # Run scheduled callbacks explicitly, without a wall clock or a live event loop.
    callbacks = []
    monkeypatch.setattr(root, "after", lambda delay, fn: callbacks.append(fn))
    monkeypatch.setattr(root, "after_cancel", lambda _: callbacks.clear())

    def descendants(widget):
        for child in widget.winfo_children():
            yield child
            yield from descendants(child)

    def button(text):
        return next(w for w in widgets if isinstance(w, ttk.Button) and w.cget("text") == text)

    def labels():
        return "\n".join(str(w.cget("text")) for w in widgets if isinstance(w, ttk.Label))

    parent, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with parent, child:
        parent.setblocking(False)
        control = Panel(parent)
        values = [1.] * (7 if damping_only else 16)
        control.send(dict(initial=values, ceiling=[2.] * len(values), damping_only=damping_only,
                          joints=not damping_only, joint_toggle=not damping_only,
                          mode="fixed" if damping_only else "mass"))
        try:
            window(child)
            widgets = list(descendants(root))
            assert control.read() == "ready"
            switch = button("中文")
            assert "Starting" in labels()
            assert button("Apply").instate(["disabled"])
            switch.invoke()
            assert "启动中" in labels()
            state = dict(state="ON", mode="fixed" if damping_only else "mass", speed=0., spin=0.,
                         mm=0., deg=0., torque=1., limited=True, values=values, active_d=[1.] * 6,
                         ack=0, message="", message_en="", joints=not damping_only, joint_weight=1.,
                         joint3_command=7., joint3_feedback=None)
            control.send(state)
            callbacks.pop(0)()
            assert "已达限幅" in labels()
            field = next(w for w in widgets if type(w) is ttk.Entry)
            field.delete(0, "end")
            field.insert(0, "-1")
            button("应用参数").invoke()
            assert "未应用" in labels()
            if not damping_only:
                mode = next(w for w in widgets if isinstance(w, ttk.Combobox))
                assert mode.get() == "等效质量"
                mode.current(0)
            switch.invoke()
            assert "Limit reached" in labels() and "Not applied" in labels()
            assert field.get() == "-1" and control.read() is None
            field.delete(0, "end")
            field.insert(0, "1.23")
            if not damping_only:
                assert mode.get() == "Fixed"
            button("Apply").invoke()
            assert control.read() == dict(id=1, action="apply", values=[1.23, *values[1:]], mode="fixed")
            switch.invoke()
            assert button("应用参数").instate(["disabled"])
            assert "等待控制器确认" in labels()
            control.send(dict(state, ack=1, message="已接受参数", message_en="Accepted"))
            callbacks.pop(0)()
            assert "已接受参数" in labels() and field.get() == "1.23"
            switch.invoke()
            assert "Accepted" in labels()
            if damping_only:
                control.send(dict(state, state="越界支撑", resume_damping=True, ack=1))
                callbacks.pop(0)()
                assert "Boundary damping" in labels()
                assert button("Apply").instate(["disabled"])
                assert button("Cancel resume").instate(["!disabled"])
                assert "Damping resumes on return" in labels()
                button("Cancel resume").invoke()
                assert control.read() == dict(id=2, action="off")
                control.send(dict(state, state="OFF", ack=2, message_en="Cancelled"))
                callbacks.pop(0)()
                assert "Cancelled" in labels()
                assert button("Enable damping").instate(["!disabled"])
            ack = 2 if damping_only else 1
            name = "damping" if damping_only else "impedance"
            control.send(dict(state, boundary_axes=["J2"], ack=ack))
            callbacks.pop(0)()
            assert f"{name.capitalize()} ON" in labels()
            assert "Joint limit protection on J2" in labels()
            assert button("Apply").instate(["disabled"])
            button(f"Disable {name}").invoke()
            assert control.read() == dict(id=ack + 1, action="off")
            control.send(dict(state, state="OFF", boundary_axes=["J2"], ack=ack + 1, message_en="Off"))
            callbacks.pop(0)()
            assert button(f"Enable {name}").instate(["!disabled"])
            switch.invoke()
            assert "J2 边界保护" in labels()
            switch.invoke()
            # Terminal switch while the panel stays open.
            control.send(dict(state, boundary_axes=[], ack=ack + 1, message_en="Enabled from terminal"))
            callbacks.pop(0)()
            assert "Enabled from terminal" in labels()
            assert button(f"Disable {name}").instate(["!disabled"])
            control.send(dict(phase="正在准备回零", phase_en="Preparing to return home"))
            callbacks.pop(0)()
            assert "Preparing to return home" in labels()
            switch.invoke()
            assert "正在准备回零" in labels() and button("应用参数").instate(["disabled"])
            assert control.read() is None
        finally:
            root.destroy()
