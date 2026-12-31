"""Analytic signals and measured-file formats only. No hardware or physics backend."""
from dataclasses import replace

import numpy as np
import pytest

from reBotArm_control_py.calibration.drive import PhaseGuard
from reBotArm_control_py.calibration.metrics import (
    Estimate, Score, friction_fit, score_trial, search_gains, trial_guard,
)
from reBotArm_control_py.calibration.ripple import analyze_pair, fit_ripple


def linear_pair():
    q = np.linspace(-.48, .48, 1200)
    return np.r_[q, q[::-1]], np.repeat([.10, -.10], len(q))


@pytest.mark.parametrize("variant,j,k,h", [
    ("rs", 0, 126, 252), ("rs", 4, 240, 140), ("dm", 2, 40, 120), ("dm", 4, 280, 140),
])
def test_forward_reverse_cogging(variant, j, k, h):
    q, v = linear_pair()
    y = .15 - .08*q + .52*np.sign(v) + .23*np.cos(k*q) - .12*np.sin(k*q) + .06*np.sin(h*q)
    fit = fit_ripple(q, v, y, variant, j)
    fit.require_accepted(j)
    np.testing.assert_allclose(fit.terms, [(k, .23, -.12), (h, 0, .06)], atol=1.e-9)
    assert fit.counts == (1200, 1200) and fit.r2 > .99
    assert all(before > after for before, after in fit.directional_rms)


def test_fit_rejects_weak_coverage_and_bad_directions():
    q, v = linear_pair()
    with pytest.raises(ValueError, match="双向"):
        fit_ripple(q, abs(v), q, "rs", 0)
    with pytest.raises(ValueError, match="覆盖"):
        fit_ripple(q*0., v, q, "rs", 0)
    b = np.cos(q*126)
    for y in (.012*b, np.sign(v)*b, b*.046 + np.sin(q*51),
              np.where(v > 0, .4, .03)*b):
        fit = fit_ripple(q, v, y, "rs", 0)
        with pytest.raises(ValueError, match="未发布"):
            fit.require_accepted(0)
    fit = fit_ripple(q, v, 1.6*b, "rs", 0)
    assert fit.terms[0][1] == pytest.approx(1.2)


def lockin_data(level, delay=0., sign=1.):
    # A position residual with 126 and 252 cycles/revolution, modulated by
    # direction-dependent transport delay. No synthetic plant or feedback loop.
    t = np.arange(0., 7., .004)
    velocity = np.where(t < 3.5, .25, -.25)
    q = .25*(1.75-abs(t-3.5))
    y = np.zeros_like(q)
    for k, target in ((126, .85), (252, .55)):
        y += .00042 * (target*np.cos(k*q) - sign*level*np.cos(k*(q-velocity*delay)))
    return t, q-y, q


@pytest.mark.parametrize("probe", [.25, .50, .75, 1.])
def test_lockin_normalizes_actual_probe_and_preserves_unobserved_slot(probe):
    terms = [(126, .20, 0.), (252, .12, 0.), (280, .001, 0.)]
    result = analyze_pair(lockin_data(0), lockin_data(probe, .004), terms, probe_scale=probe)
    assert result.improves and result.after_deg < result.before_deg*.1
    assert result.scales == pytest.approx((.85, .55, 0.), abs=.05)
    assert result.lead_s == pytest.approx(.004, abs=.00051)


def test_weak_single_direction_and_wrong_sign_do_not_allow_a_larger_probe():
    terms = [(126, .2, 0.), (252, .12, 0.)]
    off = lockin_data(0.)
    assert not analyze_pair(off, off, terms).valid
    assert not analyze_pair(off, lockin_data(.5, sign=-1), terms, probe_scale=.5).improves
    one_direction = tuple(z[:800] for z in off)
    assert not analyze_pair(one_direction, lockin_data(1.), terms).valid
    with pytest.raises(ValueError):
        analyze_pair(off, lockin_data(1.), terms, probe_scale=0.)


def test_friction_separates_bias_coulomb_and_drag():
    v = np.deg2rad(np.repeat([6., -6., 15., -15.], 220))
    y = .18 + .4*np.sign(v) + .11*v
    fit = friction_fit(v, y, .5, 36.)
    assert [fit.bias_nm, fit.fc_mean, fit.fv, fit.scale] == pytest.approx([.18, .4, .11, .6])
    assert not fit.warnings
    assert friction_fit(v, y+.62, .5, 36.).warnings
    with pytest.raises(ValueError):
        friction_fit(abs(v), y, .5, 36.)


@pytest.mark.parametrize("velocity,tau,last", [(np.inf, 0., 0.), (2., 0., 0.), (.1, 33., 0.), (.1, 7., -7.)])
def test_invalid_trial_sample(velocity, tau, last):
    trial_guard(.1, 1., None, .1, 36.)
    with pytest.raises(RuntimeError):
        trial_guard(velocity, tau, last, .1, 36.)


@pytest.mark.parametrize("speed,limit", [(6., 25.), (15., 42.)])
def test_autotune_instantaneous_speed_boundary(speed, limit):
    for sign in (1., -1.):
        trial_guard(np.deg2rad(sign*(limit-.01)), 0., None, np.deg2rad(speed), 36.)
        with pytest.raises(RuntimeError, match="瞬时速度超限"):
            trial_guard(np.deg2rad(sign*(limit+.01)), 0., None, np.deg2rad(speed), 36.)


def test_phase_veto_only_for_active_axes_with_sustained_opposite_correlation():
    guard = PhaseGuard()
    active = np.array([True, True, False, False, False, False])
    for i in range(850):
        x = np.cos(126*.24*i*.004)*np.ones(6)
        guard.update(.004, np.full(6, .24), np.zeros(6), x*[1, -1, -1, -1, -1, -1], x, active)
    assert guard.muted.tolist() == [False, True, False, False, False, False]
    assert guard.scale[1] == 0.


def test_spectral_score_and_lag_rejection():
    t = np.arange(0., 4., .004)
    z = np.zeros_like(t)
    def score(hz):
        return score_trial(t, z, .002*np.sin(2*np.pi*hz*t), z, z, .2)
    for hz, band in ((3., "low_mm"), (8., "mid_mm"), (21., "high_mm")):
        # At 250 -> 100 Hz every other 10 ms sample is the average of
        # neighbours at ±2 ms. Its image is at 50-hz, outside the low/mid
        # bands but still included in the high band for the 21 Hz signal.
        halfstep = np.cos(2*np.pi*hz*.002)
        gain = (1+halfstep)/2 if hz != 21 else np.sqrt((1+halfstep**2)/2)
        assert getattr(score(hz), band) == pytest.approx(.4*gain/np.sqrt(2), rel=1.e-4)
    assert "高频" in score(21).reject(score(3), "rs-06")
    assert "滞后" in replace(score(3), rms_deg=.5).reject(score(3), "rs-06")
    with pytest.raises(ValueError):
        score_trial(t[::-1], z, z, z, z, .2)


SEED = Estimate("rs-06", .13, .32, .5, 105., 8., .35)
SCORE = Score(1., .1, .01, .02, .15, .13, .1)


def test_candidate_probe_stops_after_bad_first_speed_and_requires_improvement():
    seen, rejected = [], []
    current = 110., 8.
    def evaluate(pair, stage):
        assert SEED.allows(*pair)
        seen.append((pair, stage))
        if stage == "estimate":
            yield replace(SCORE, high_mm=.3)
            pytest.fail("rejected candidate must not advance to fast sweep")
        yield SCORE
        yield replace(SCORE, cost=1. if pair == current else .94)
    best, before, after = search_gains(SEED, current, evaluate, rejected=lambda *x: rejected.append(x))
    assert best == current and before == after == 1.
    assert len(rejected) == 1 and "高频" in rejected[0][2]
    assert len({p for p, _ in seen}) == len(seen)


def test_unsupported_seed_or_current_is_never_commanded():
    bad = 220., 20.
    assert not SEED.allows(*bad)
    pairs = []
    def evaluate(pair, stage):
        pairs.append(pair)
        assert SEED.allows(*pair)
        yield replace(SCORE, cost=.75 if pair[0] > SEED.kp else 1.)
    best, before, after = search_gains(SEED, bad, evaluate)
    assert pairs[0] == (105., 8.) and bad not in pairs and best[0] > 105.
    assert (before, after) == (1., .75)
    with pytest.raises(ValueError):
        search_gains(SEED, bad, evaluate, from_current=True)
    with pytest.raises(ValueError):
        search_gains(replace(SEED, inertia=.001), bad, evaluate)
