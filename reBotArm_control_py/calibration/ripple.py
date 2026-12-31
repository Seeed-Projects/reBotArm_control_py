"""Bidirectional cogging calibration and two-pass amplitude/phase identification.

Numerical conventions follow Rebot-PolicyIK 13_ripple_calibrate.py and
mit_autotune.py. Angles are in radians and the fitted torque is in N m.
"""
from dataclasses import dataclass
from hashlib import sha256
import xml.etree.ElementTree as ET

import numpy as np

from ..dynamics.rs_urdf import TAG, _checksum


ORDERS = {
    "rs": ((126, 252),) * 3 + ((140, 240, 280),) * 3,
    "dm": ((40, 80, 120, 280, 480, 560),) * 3 + ((120, 140, 240, 280),) * 3,
}
AMPLITUDES = {"rs": (1.2,) * 3 + (.45,) * 3, "dm": (1.5,) * 3 + (.45,) * 3}


@dataclass(frozen=True)
class RippleFit:
    # Export only the accepted components, in decreasing amplitude order.
    terms: tuple
    diagnostic: tuple
    rms_before: float
    rms_after: float
    r2: float
    counts: tuple
    directional_rms: tuple = ()

    def require_accepted(self, axis):
        if not self.terms:
            raise ValueError(f"J{axis+1} 无幅值和双向相位均可靠的谐波，未发布标定")
        if (not np.isfinite(self.r2) or self.r2 < .10
                or any(after >= before for before, after in self.directional_rms)):
            raise ValueError(f"J{axis+1} 齿槽拟合 R²={self.r2:.3f} 或单向残差未改善，未发布标定")


def fit_ripple(q, velocity, residual, variant, axis):
    """Separate angle harmonics from gravity trend and direction-dependent drag."""
    q, velocity, residual = np.asarray([q, velocity, residual], dtype=float)
    if q.ndim != 1 or not len(q) or not np.isfinite([q, velocity, residual]).all():
        raise ValueError("齿槽记录缺失或含无效反馈")
    use = abs(velocity) >= max(np.deg2rad(1.5), .4 * np.median(abs(velocity)))
    x, sign, y = q[use], np.sign(velocity[use]), residual[use]
    forward, reverse = sign > 0, sign < 0
    counts = (int(forward.sum()), int(reverse.sum()))
    if min(counts) < 20:
        raise ValueError(f"J{axis+1} 双向有效采样不足 {counts}")
    orders = ORDERS[variant][axis]
    base = np.column_stack([np.ones_like(x), x - x.mean(), sign])
    phase = x[:, None] * orders
    design = np.column_stack([base, np.cos(phase), np.sin(phase)])
    coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != design.shape[1]:
        raise ValueError(f"J{axis+1} 有效角度覆盖不足，无法区分谐波")
    detrended = y - base @ np.linalg.lstsq(base, y, rcond=None)[0]
    fitted = np.zeros_like(y)
    candidates, diagnostics = [], []
    for m, order in enumerate(orders):
        cols = [3 + m, 3 + m + len(orders)]
        c, s = coef[cols]
        phases = []
        for direction in (forward, reverse):
            a = design[direction][:, [0, 1, *cols]]
            b, _, direction_rank, _ = np.linalg.lstsq(a, y[direction], rcond=None)
            if direction_rank < 4:
                raise ValueError(f"J{axis+1} 单向角度覆盖不足，无法确认相位")
            phases.append(float(np.rad2deg(np.arctan2(b[3], b[2]))))
        diff = abs((phases[0] - phases[1] + 180.) % 360. - 180.)
        amp = float(np.hypot(c, s))
        keep = amp >= .025 and diff <= 55.
        diagnostics.append(dict(order=order, amplitude_nm=amp, forward_deg=phases[0],
                                reverse_deg=phases[1], difference_deg=diff, accepted=keep))
        if keep:
            factor = min(1., AMPLITUDES[variant][axis] / amp)
            c, s = float(c * factor), float(s * factor)
            candidates.append((order, c, s))
            fitted += design[:, cols] @ [c, s]
    candidates.sort(key=lambda t: -np.hypot(*t[1:]))
    before, after = (float(np.sqrt(np.mean(r*r))) for r in (detrended, detrended - fitted))
    r2 = 1. - (after / before)**2 if before > 1.e-12 else 0.
    directional = tuple(tuple(float(np.sqrt(np.mean(r[mask]**2))) for r in (detrended, detrended-fitted))
                        for mask in (forward, reverse))
    return RippleFit(tuple(candidates), tuple(diagnostics), before, after, r2, counts, directional)


def with_ripple(raw, source_digest, updates):
    """Amend a previously validated model, preserving the full RS gravity extension."""
    if sha256(raw).hexdigest() != source_digest:
        raise ValueError("采集期间辨识文件已改变")
    if not updates:
        raise ValueError("未获得齿槽拟合结果")
    root = ET.fromstring(raw, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    for axis, fit in updates.items():
        fit.require_accepted(axis)
        joint = root.find(f"joint[@name='joint{axis+1}']")
        if joint is None:
            raise ValueError(f"Missing joint{axis+1}")
        for old in joint.findall("torque_ripple"):
            joint.remove(old)
        node = ET.SubElement(joint, "torque_ripple", offset_nm="0")
        for order, c, s in fit.terms:
            ET.SubElement(node, "harmonic", order=str(order), cos_nm=f"{c:.9f}", sin_nm=f"{s:.9f}")
    ext = root.find(TAG)
    if ext is not None:
        ext.attrib.pop("sha256")
        ext.set("sha256", _checksum(root))
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"


@dataclass(frozen=True)
class LockIn:
    scales: tuple
    lead_s: float
    before_deg: float
    after_deg: float
    correlation: tuple
    alpha: tuple
    valid: bool
    total_correlation: float = 0.

    @property
    def improves(self):
        return self.valid and self.total_correlation >= .25 and self.after_deg < self.before_deg


def _projections(samples, terms):
    """Return complex in-phase/quadrature error in each direction, per order."""
    t, ref, q = np.asarray(samples, dtype=float)
    if len(t) < 30 or not np.isfinite([t, ref, q]).all() or np.any(np.diff(t) <= 0):
        return {}
    vel = np.gradient(ref, t)
    order, c, s = np.array(terms).T
    answer = {}
    for sign in (1, -1):
        idx = np.flatnonzero(vel * sign >= np.deg2rad(8.))
        breaks = np.flatnonzero((np.diff(idx) > 1) | (np.diff(t[idx]) >= .2)) + 1
        parts, errors, speeds = [], [], []
        for span in np.split(idx, breaks):
            if len(span) < 16:
                continue
            time = t[span] - t[span[0]]
            err = q[span] - ref[span]
            degree = 2 if len(span) >= 24 else 1
            errors.append(err - np.polyval(np.polyfit(time, err, degree), time))
            speeds.extend(vel[span])
            basis = (c + 1j*s) * np.exp(-1j * np.outer(q[span], order))
            parts.append(basis - basis.mean(axis=0))
        if not parts:
            continue
        basis = np.vstack(parts)
        norm = (np.sqrt(np.mean(basis.real**2, axis=0)) + np.sqrt(np.mean(basis.imag**2, axis=0))) / 2.
        if min(norm) < 1.e-6:
            continue
        a = np.column_stack((basis.real/norm, basis.imag/norm))
        coef, _, rank, _ = np.linalg.lstsq(a, np.concatenate(errors), rcond=None)
        if rank == len(coef):
            u, v = np.split(coef, 2)
            answer[sign] = u + 1j*v, np.median(speeds)
    return answer


def ripple_rms(terms):
    return float(np.sqrt(.5 * sum(c*c + s*s for k, c, s in terms if k)))


def analyze_pair(off, on, terms, *, probe_scale=1.):
    """Compare a partial-amplitude probe with the off trace at 15 deg/s."""
    if not 0 < probe_scale <= 1:
        raise ValueError("齿槽试探比例应在 (0, 1] 内")
    invalid = LockIn((0.,)*len(terms), 0., 0., 0., (), (), False)
    if not terms or ripple_rms(terms) < .03:
        return invalid
    energy = np.array([.5 * (c*c+s*s) for _, c, s in terms])
    index = np.flatnonzero(energy >= .015**2)
    if not len(index):
        index = np.arange(len(terms))
    a, b = (_projections(samples, [terms[i] for i in index]) for samples in (off, on))
    if not all(d in a and d in b for d in (1, -1)):
        return invalid
    x, y = (np.array([run[d][0] for d in (1, -1)]) for run in (a, b))
    speed = np.array([(a[d][1] + b[d][1]) / 2 for d in (1, -1)])
    delta = y - x
    measurable = np.rad2deg(np.sqrt(np.mean(abs(delta)**2, axis=0))) >= .0015
    if not measurable.any():
        return invalid
    index, x, delta = index[measurable], x[:, measurable], delta[:, measurable]
    # Test detectability on measured error first, then infer the response to
    # a unit command. Scaling noise up before testing it creates false positives.
    delta = delta / probe_scale
    phase_rate = np.outer(speed, [terms[i][0] for i in index])
    initial = np.mean(abs(x)**2, axis=0)
    power = np.mean(abs(delta)**2, axis=0)

    def score(lead, applied=None):
        change = delta * np.exp(1j * phase_rate * lead)
        cross = -np.mean((x.conj()*change).real, axis=0)
        alpha = cross / power
        corr = cross / np.maximum(np.sqrt(initial * power), 1.e-18)
        enabled = (alpha > .05) & ((corr >= .25) | (np.rad2deg(np.sqrt(initial)) < .0025))
        scales = np.where(enabled, np.minimum(1., alpha), 0.) if applied is None else applied
        loss = np.mean(abs(x + scales * change)**2, axis=0).sum()
        return loss, scales, alpha, corr

    base = score(0.)
    lead, best = 0., base
    before = float(np.rad2deg(np.sqrt(initial.sum())))
    if before >= .003:
        for tick in range(1, 11):
            result = score(tick * .0005)
            if result[0] < best[0] and result[0] <= .95 * base[0]:
                lead, best = tick * .0005, result
    scales = np.round(best[1] / .05) / 20
    if not scales.any():
        lead = 0.
    loss, _, alpha, corr = score(lead, scales)
    full = np.zeros(len(terms))
    full[index] = scales
    total = float(np.dot(alpha, power) / max(np.sqrt(initial.sum() * power.sum()), 1.e-18))
    return LockIn(tuple(map(float, full)), lead, before, float(np.rad2deg(np.sqrt(loss))),
                  tuple(map(float, corr)), tuple(map(float, alpha)), True, total)
