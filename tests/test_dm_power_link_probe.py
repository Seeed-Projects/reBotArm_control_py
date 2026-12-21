import csv
import io
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools.diagnostics import dm_power_link_probe as probe


@pytest.mark.parametrize("fault", [None, "enabled", "voltage", "id"])
def test_dm_power_probe_uses_only_queries(fault):
    joints = probe.load_cfg("rebotarm_dm.yaml")["joints"][:6]
    bus = Mock(spec=["add_damiao_motor", "poll_feedback_once"])

    def motor(ident, host, model):
        # Any attempt to enable, disable, write parameters or send a setpoint fails.
        m = Mock(spec=["get_state_snapshot", "request_feedback", "damiao_get_param_f32",
                       "damiao_get_param_u32"])
        state = SimpleNamespace(can_id=ident, arbitration_id=host, pos=0., vel=0.,
                                torq=0., t_mos=25., t_rotor=25., status_code=int(fault == "enabled"))
        m.get_state_snapshot.return_value = None

        def respond():
            m.get_state_snapshot.return_value = SimpleNamespace(
                state=state, feedback_sequence=m.request_feedback.call_count, feedback_age_s=0.)

        m.request_feedback.side_effect = respond
        m.damiao_get_param_f32.side_effect = lambda rid, timeout: {
            0: 15., 29: 32., 60: 35. if fault == "voltage" else 24.
        }[rid]
        m.damiao_get_param_u32.side_effect = lambda rid, timeout: {
            7: host, 8: 0 if fault == "id" else ident, 9: 0, 14: 1, 35: 4, 36: 54
        }[rid]
        return m

    bus.add_damiao_motor.side_effect = motor
    sink = io.StringIO()
    if fault:
        with pytest.raises(RuntimeError, match={"voltage": "母线电压异常", "id": "ID", "enabled": "已使能"}[fault]):
            probe.probe(bus, joints, csv.writer(sink), 6)
        return
    probe.probe(bus, joints, csv.writer(sink), 6)
    rows = list(csv.DictReader(io.StringIO(sink.getvalue())))
    assert [int(row["voltage_joint"]) for row in rows] == list(range(1, 7)) * 2
    assert all(float(row["vbus_v"]) == 24 for row in rows)
    assert all(row["recovered_batches"] == "0" for row in rows)
