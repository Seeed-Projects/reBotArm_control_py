"""Model estimates, friction regression, vibration scoring and MIT search.

Reference: Rebot-PolicyIK dfc257204f18, mit_autotune.py. The estimator uses
the same validated, frame-adapted model as our servo, including RS fused fits.
"""
from dataclasses import dataclass
from math import ceil, floor, isfinite, pi, sqrt

import numpy as np
import pinocchio as pin


@dataclass(frozen=True)
class Motor:
    kp_min: float
    kp_max: float
    kd_min: float
    kd_max: float
    wire_kd: float
    rotor: float
    hz: float
    damping: float
    effort: float
    chatter: float
    error_mm: float
    zeta_low: float
    zeta_high: float
    stribeck: float = 0.


MOTORS = {
    "rs-06": Motor(70, 220, 5, 22, 100, .030, 4.5, 1.10, 36, .14, 2.2, .70, 1.65),
    "rs-00": Motor(40, 200, 2, 7.5, 5, .020, 8.2, 1.08, 14, .06, 1.8, .72, 1.60),
    "4340P": Motor(120, 260, 6, 15, 5, .055, 4.8, .95, 27, .12, 1.6, .68, 1.45, 1.5),
    "4310": Motor(28, 75, 1.5, 5, 5, .015, 7.5, 1.10, 7, .045, 1.8, .70, 1.40),
}


def _grid(value, low, high, step):
    """Round inward to the nearest *feasible* grid point."""
    if low > high:
        return None
    first, last = ceil(low / step - 1.e-10), floor(high / step + 1.e-10)
    if first > last:
        return None
    result = round(min(last, max(first, round(float(value) / step))) * step, 3)
    return float(result) if low <= result <= high else None


@dataclass(frozen=True)
class Estimate:
    model: str
    inertia: float
    lever: float
    fc: float
    kp: float
    kd: float | None
    friction_scale: float

    @property
    def motor(self):
        return MOTORS[self.model]

    def kd_window(self, kp):
        m = self.motor
        if (self.inertia < .002 or not isfinite(self.inertia)
                or kp is None or not m.kp_min <= kp <= m.kp_max):
            return float("inf"), -float("inf")
        critical = 2 * sqrt(kp * self.inertia)
        return max(m.kd_min, m.zeta_low*critical), min(m.kd_max, m.zeta_high*critical)

    def allows(self, kp, kd):
        lo, hi = self.kd_window(kp)
        return kd is not None and lo <= kd <= hi

    @property
    def feasible(self):
        return self.allows(self.kp, self.kd)

    def kp_probes(self, kp):
        m = self.motor
        hi = max(m.kp_min, min(m.kp_max, (m.kd_max/(2*m.zeta_low))**2 / self.inertia))
        groups = _probes(kp, m.kp_min, hi, 5. if kp >= 60 else 2., (1.18, 1.35))
        return tuple([k for k in g if self.coupled_kd(kp, self.kd, k) is not None] for g in groups)

    def kd_probes(self, kp, kd):
        ideal = 2 * self.motor.damping * sqrt(kp * self.inertia)
        return _probes(kd, *self.kd_window(kp), .5 if kd >= 5 else .2, (1.2, 1.4), ideal)

    def coupled_kd(self, kp, kd, proposed):
        return _grid(kd * sqrt(proposed/kp), *self.kd_window(proposed), .1)


def _probes(value, low, high, step, upper_factors, target=None):
    center = _grid(value, low, high, step)
    if center is None:
        return [], []
    probes = [r*center for r in (.82, .68, *upper_factors)]
    if target is not None:
        probes.append(target)
    groups = ([], [])
    for x in probes:
        y = _grid(x, low, high, step)
        if y is None:
            continue
        group = groups[int(y > center)]
        if abs(y-center) >= .5*step and all(abs(y-g) >= .99*step for g in group):
            group.append(y)
    return groups


def estimate(dynamics, models):
    """PolicyIK stage 1. The 24 postures are numerical samples only, never commands."""
    m = dynamics.model
    data = m.createData()
    rs = dynamics.variant == "rs"
    center = np.array([0., 50., 65., -15., 0., 0.]) * (1 if rs else -1)
    rng = np.random.default_rng(20261214)
    offsets = np.vstack([np.zeros(6), rng.uniform(-1., 1., (23, 6))])
    poses = np.deg2rad(center + offsets * [45., 25., 25., 35., 35., 40.])
    poses = np.clip(poses, m.lowerPositionLimit[:6] + .05, m.upperPositionLimit[:6] - .05)
    frame = m.getFrameId("gripper_end" if rs else "end_link")
    masses, distances = [], []
    for q in poses:
        masses.append(np.diag(pin.crba(m, data, q)).copy())
        jac = pin.computeFrameJacobian(m, data, q, frame, pin.LOCAL_WORLD_ALIGNED)
        distances.append(np.linalg.norm(jac[:3, :6], axis=0))
    inertia = np.percentile(masses, 75, axis=0)
    lever = np.median(distances, axis=0)
    scale = .35 if rs else .50
    result = []
    for j, model in enumerate(models):
        spec = MOTORS[model]
        # The fused RS export includes the rotor in the identified inertia.
        # For a plain link-only model, account for any armature CRBA already added.
        extra = 0. if dynamics.urdf_kind == "rs-fused" else max(0., spec.rotor - float(m.armature[j]))
        mass = float(inertia[j]) + extra
        fc = float(dynamics.fc[j])
        target = spec.hz * (.22/max(mass, .22))**.35
        disturbance = (1.-scale) * fc * max(lever[j], .15) * 1000 / spec.error_mm
        raw = max(mass * (2*pi*target)**2, disturbance)
        upper = min(spec.kp_max, (spec.kd_max / (2*spec.zeta_low))**2 / max(mass, .002))
        kp = _grid(raw, spec.kp_min, max(upper, spec.kp_min), 5 if raw >= 60 else 2)
        critical = 2 * sqrt(max(mass, .002) * kp)
        kd = spec.damping * critical + spec.stribeck * fc
        limits = Estimate(model, mass, float(lever[j]), fc, kp, kd, scale).kd_window(kp)
        kd = _grid(kd, *limits, .5 if kd >= 5 else .1)
        result.append(Estimate(model, mass, float(lever[j]), fc, kp, kd, scale))
    return tuple(result)


@dataclass(frozen=True)
class Friction:
    bias_nm: float
    fc_pos: float
    fc_neg: float
    fc_mean: float
    fc_slow: float
    fc_fast: float
    fv: float
    asymmetry_nm: float
    stribeck_drop_nm: float
    recommended_boost: float
    scale: float
    warnings: tuple


def friction_fit(velocity, residual, fc_model, effort):
    """Fit bias + Coulomb sign + viscous velocity, then compare slow and fast sliding."""
    v, y = np.asarray([velocity, residual], dtype=float)
    if v.ndim != 1 or not np.isfinite([v, y]).all():
        raise ValueError("无效摩擦记录")
    use = abs(v) >= np.deg2rad(2)
    v, y = v[use], y[use]
    if min(np.count_nonzero(v > 0), np.count_nonzero(v < 0)) < 15:
        raise ValueError("双向摩擦记录不足")
    a = np.column_stack((np.ones_like(v), np.sign(v), v))
    (intercept, _, fv), _, rank, _ = np.linalg.lstsq(a, y, rcond=None)
    if rank < 3:
        raise ValueError("无法区分库仑摩擦和黏滞摩擦")
    z = y - fv*v
    pos, neg = np.median(z[v > 0]), np.median(z[v < 0])
    bias, mean = (pos + neg)/2, max(0., (pos - neg)/2)

    def drag(mask):
        p, n = y[mask & (v > 0)], y[mask & (v < 0)]
        if min(len(p), len(n)) < 8:
            raise ValueError("缺少低速或中速双向摩擦数据")
        return (np.median(p) - np.median(n)) / 2

    slow = drag(abs(v) <= np.deg2rad(8))
    fast = drag(abs(v) >= np.deg2rad(12))
    drop = max(0., slow - fast)
    notes = []
    if abs(bias) > (.55 if effort >= 20. else .22):
        notes.append("重力残差较大，请检查负载与线缆")
    if drop > .10:
        notes.append("检测到 Stribeck 低速摩擦峰")
    scale = boost = 0.
    if fc_model > .02 and mean > .02:
        if drop > .10:
            target = min(.85 * mean, .92 * max(.05, fast))
            boost = round(min(.30, .75 * drop / fc_model), 2)
        else:
            target = min(.75 * mean, .80 * min(mean, max(.05, fast)))
        scale = _grid(target / fc_model, 0., .9, .05)
    return Friction(float(bias), max(0., pos-intercept), max(0., intercept-neg), mean,
                    max(0., slow), max(0., fast), float(fv), abs(pos+neg), drop, boost, scale, tuple(notes))


def trial_guard(velocity, tau, previous, speed, effort):
    """PolicyIK example 14 per-sample checks for live MIT tuning trials."""
    if not (isfinite(velocity) and isfinite(tau)):
        raise RuntimeError("调参反馈含无效数值")
    if abs(velocity) > max(np.deg2rad(25.), 2.8 * speed):
        raise RuntimeError(f"瞬时速度超限 {np.rad2deg(velocity):+.1f} °/s")
    if abs(tau) > .90 * effort:
        raise RuntimeError(f"力矩接近上限 {tau:+.2f} Nm")
    if previous is not None and abs(tau - previous) > .35 * effort:
        raise RuntimeError(f"力矩突变 {tau-previous:+.2f} Nm")


@dataclass(frozen=True)
class Score:
    cost: float
    low_mm: float
    mid_mm: float
    high_mm: float
    rms_deg: float
    chatter_nm: float
    velocity_high_deg_s: float

    def reject(self, baseline, model):
        if self.high_mm > max(.08, baseline.high_mm * 1.8):
            return "高频抖动增加"
        if self.chatter_nm > max(MOTORS[model].chatter * 3., baseline.chatter_nm * 2.):
            return "力矩颤振增加"
        if (model == "4310" and baseline.velocity_high_deg_s > 0.
                and self.velocity_high_deg_s > max(2.2, 1.45 * baseline.velocity_high_deg_s)):
            return "高频速度颤振增加"
        if baseline.rms_deg >= .08 and self.rms_deg > max(.22, 1.25 * baseline.rms_deg):
            return "跟踪滞后增大"
        return ""


def score_trial(t, ref, q, dq, tau, lever):
    """Hann-windowed encoder residual at 100 Hz, projected through the equivalent lever."""
    t, ref, q, dq, tau = np.asarray([t, ref, q, dq, tau], dtype=float)
    if (t.ndim != 1 or len(t) < 40 or t[-1]-t[0] < .8 or np.any(np.diff(t) <= 0)
            or not np.isfinite([t, ref, q, dq, tau]).all()):
        raise ValueError("调参试验数据不完整")
    grid = np.arange(t[0], t[-1], .01)
    n = len(grid)
    freq = np.fft.rfftfreq(n, .01)
    window = np.hanning(n)
    window /= np.sqrt(np.mean(window**2))
    error = np.interp(grid, t, q-ref)
    spectrum = np.fft.rfft((error-error.mean()) * window)
    velocity = np.interp(grid, t, dq) - np.gradient(np.interp(grid, t, ref), .01)
    v_spectrum = np.fft.rfft(velocity * window)

    def band(values, lo, hi):
        return float(np.linalg.norm(values[(freq >= lo) & (freq < hi)]) * sqrt(2) / n)

    radius = max(float(lever), .15) * 1000.
    low, mid, high = (band(spectrum, lo, hi) * radius for lo, hi in ((1.5, 6), (6, 15), (15, 40)))
    rms = sqrt(np.mean((ref-q)**2))
    cost = 1.15*low + .90*mid + 1.10*high + .12*rms*radius
    return Score(cost, low, mid, high, float(np.rad2deg(rms)), float(np.std(np.diff(tau))),
                 float(np.rad2deg(band(v_spectrum, 10, 35))))


def search_gains(est, current, evaluate, *, from_current=False, rejected=None):
    """Probe current, physics estimate, coupled Kp/Kd, then Kd alone.

    The callback runs one or two speeds. Hard faults propagate immediately.
    A soft regression rejects that candidate, never the known-good baseline.
    """
    seed = (est.kp, est.kd)
    current_ok = est.allows(*current)
    if not est.feasible or (from_current and not current_ok):
        raise ValueError("没有符合当前估算的增益基线")
    cache, vetoed = {}, set()

    def trial(pair, stage, baseline=None):
        if pair in vetoed or not est.allows(*pair):
            return float("inf")
        result = cache[pair] if pair in cache else evaluate(pair, stage)
        scores = []
        for index, score in enumerate(result):
            if not isfinite(score.cost):
                raise ValueError("无效的试验代价")
            if baseline is not None:
                if index >= len(cache[baseline]):
                    raise ValueError("Trial speed mismatch")
                reason = score.reject(cache[baseline][index], est.model)
                if reason:
                    # The callback is a generator: a bad slow trial must not
                    # advance to the faster pass with the same gains.
                    vetoed.add(pair)
                    if rejected:
                        rejected(pair, stage, reason)
                    return float("inf")
            scores.append(score)
        if len(scores) not in (1, 2):
            raise ValueError("Expected one or two trial speeds")
        if baseline is not None and len(scores) != len(cache[baseline]):
            raise ValueError("Trial speed mismatch")
        cache[pair] = tuple(scores)
        return scores[0].cost if len(scores) == 1 else .55*scores[0].cost + .45*scores[1].cost

    start = current if current_ok else seed
    original = trial(start, "current" if current_ok else "estimate")
    best, cost = start, original
    if not from_current and current_ok:
        candidate = trial(seed, "estimate", current)
        if candidate < cost:
            best, cost = seed, candidate
    reference = best
    for kind in ("kp", "kd"):
        groups = est.kp_probes(best[0]) if kind == "kp" else est.kd_probes(*best)
        for direction, candidates in zip(("-", "+"), groups):
            for x in candidates:
                pair = (x, est.coupled_kd(*best, x)) if kind == "kp" else (best[0], x)
                value = trial(pair, kind + direction, reference)
                if not isfinite(value):
                    break
                if value < cost:
                    best, cost = pair, value
                elif direction == "+":
                    break
    if current_ok and cost >= .95 * original:
        best, cost = start, original
    return best, original, cost
