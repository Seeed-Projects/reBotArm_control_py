"""Acceptance checks consume only time-aligned measurements supplied as files."""
import numpy as np
import pytest

from tools.assess_b601_motion import EXTERNAL, assess


def _record(path, offset=0., *, change=None, rate=100):
    t = np.linspace(0., 4., 4*rate + 1)
    ref = np.zeros((len(t), 7))
    ref[:, 0] = 20. * np.minimum(t, 2.)
    ref[:, -1] = 1.
    actual = ref.copy()
    actual[:, 1] += offset
    actual[1::2, 3:] *= -1.  # q and -q denote the same rotation
    matrix = np.column_stack([t, actual, ref])
    if change:
        change(matrix)
    np.savetxt(path, matrix, header=",".join(EXTERNAL), delimiter=",", comments="")
    return path


def test_compare_different_capture_rates_and_quaternion_signs(tmp_path):
    reference = _record(tmp_path / "a.csv", 1., rate=80)
    trial = _record(tmp_path / "b.csv", .25, rate=200)
    result = assess(trial, reference)
    assert result["improvement_percent"] == pytest.approx(75.)
    assert result["improved_at_least_30_percent"] is True
    assert result["candidate"]["hold_worst_mm"] == pytest.approx(.25)
    assert result["candidate"]["tracking_rms_deg"] == pytest.approx(0.)
    assert result["candidate"]["jitter_pp_mm"] == 0.
    assert result["candidate"]["within_1mm_05deg"]
    assert assess(trial, _record(tmp_path / "c.csv"))["improvement_percent"] is None


def test_hold_checks_entire_window(tmp_path):
    trial = _record(tmp_path / "a.csv", change=lambda m: m.__setitem__((350, 3), 3.))
    result = assess(trial)["candidate"]
    assert result["final_mm"] == 0.
    assert result["hold_worst_mm"] == pytest.approx(3.)
    assert not result["within_2mm_08deg"] and not result["jitter_within_03mm"]


@pytest.mark.parametrize("index, value", [((42, 0), .41), ((28, 1), np.nan), ((31, 5), 1.),
                                            ((335, 8), 120.), ((100, 8), -10.)])
def test_unsynchronized_or_invalid_data_rejected(tmp_path, index, value):
    reference = _record(tmp_path / "a.csv")
    trial = _record(tmp_path / "b.csv", change=lambda m: m.__setitem__(index, value))
    with pytest.raises(ValueError):
        assess(trial, reference)
