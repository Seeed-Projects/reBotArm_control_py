"""Stage order shared by offline checks, hardware acquisition and telemetry tests."""
from dataclasses import asdict
import math

import numpy as np

from .metrics import estimate, friction_fit, score_trial, search_gains
from .ripple import analyze_pair, fit_ripple
from .sweeps import plan_ripple, plan_tuning


PROBE_LEVELS = (.25, .50, .75, 1.)


def _describe(sweep):
    name = sweep.name
    if name == "on":
        name = "试探 " + "→".join(f"{v:.2f}" for v in PROBE_LEVELS)
    return f"{name} ±{sweep.amplitude_deg:g}°/{sweep.speed_deg_s:g}°/s"


def plan(ctrl, args):
    initial = np.deg2rad(args.start_deg or [0.]*6)
    entry, home = ctrl.preview(initial)
    print(f"基准姿态 {np.rad2deg(ctrl.base).round(2).tolist()} °   "
          f"离线进场 {entry.duration:.2f} s   回零 {home.duration:.2f} s")
    paths = {}
    minimum = maximum = entry.duration + home.duration
    for j in args.axes:
        try:
            if ctrl.calibrating:
                approach, passes, leave = plan_ripple(ctrl._planner, ctrl.base, j, args.speed_deg_s)
                paths[j] = (approach, passes, leave)
                sweeps = passes
                fixed = approach.duration + leave.duration + sum(x.path.duration for x in passes)
                search = 0.
            else:
                first, second = plan_tuning(ctrl._planner, ctrl.base, j, ctrl.dynamics.variant,
                                            ctrl._drive.terms[j], args.speed_deg_s, args.single_speed,
                                            args.skip_friction, j not in args.gain_axes)
                paths[j] = (first, second)
                sweeps = first + second
                fixed = sum(x.path.duration for x in first)
                search = sum(x.path.duration for x in second)
            minimum += fixed + search
            maximum += fixed + 11*search
            if not ctrl.calibrating:
                maximum += (len(PROBE_LEVELS)-1)*sum(x.path.duration for x in first if x.name == "on")
            desc = "  ".join(map(_describe, sweeps))
            if desc:
                print(f"J{j+1}  {desc}", flush=True)
        except ValueError as exc:
            raise ValueError(f"J{j+1} 轨迹检查失败，{exc}") from exc
    print(f"参考运动时长 {minimum/60:.1f}–{maximum/60:.1f} 分钟，另计到位、计算和参数切换。")
    return paths, home.duration


def initial_values(ctrl, axes):
    profile = ctrl.profile
    estimates = estimate(ctrl.dynamics, profile.models)
    print("阶段 1   等效惯量 kg·m²    力臂 m     Fc Nm     当前 Kp/Kd     离线候选 Kp/Kd")
    for j in axes:
        e = estimates[j]
        candidate = f"{e.kp:g}/{e.kd:g}" if e.feasible else "估算不可用，保留当前值"
        print(f"J{j+1} {e.model:>6}  {e.inertia:8.4f}   {e.lever:8.4f}   {e.fc:6.3f}     "
              f"{profile.kp[j]:5g}/{profile.kd[j]:g}       {candidate}")
    return estimates


def gain_axes(profile, estimates, args):
    result = []
    if not args.skip_gains:
        for j in args.axes:
            e = estimates[j]
            valid = e.allows(profile.kp[j], profile.kd[j])
            if not e.feasible or (args.from_current and not valid):
                print(f"J{j+1} 无可用的 2B 基线，保留当前增益")
                continue
            if not valid:
                print(f"J{j+1} 当前增益超出估算阻尼窗口，2B 仅从估算值开始比较")
            result.append(j)
    print(f"2B 增益寻优关节 {[j+1 for j in result]}")
    return result


def offline_profile(ctrl, estimates, axes):
    result = ctrl.profile
    for j in axes:
        e = estimates[j]
        if not e.feasible:
            raise ValueError(f"J{j+1} 无可用的离线初值，整批未写入")
        result = result.edit(j, kp=e.kp, kd=e.kd, friction_scale=e.friction_scale)
    return ctrl.check(result)


def calibrate(ctrl, paths, log):
    results = {}
    for j, (approach, passes, leave) in paths.items():
        log.note("position", axis=j+1, action="approach")
        ctrl.play(approach)
        traces = [log.take(ctrl, sweep, "13") for sweep in passes]
        log.note("position", axis=j+1, action="return")
        ctrl.play(leave)
        fit = fit_passes(traces, ctrl.dynamics.variant, j)
        results[j] = fit
        log.note("fit", axis=j+1, **asdict(fit))
    for j, fit in results.items():
        fit.require_accepted(j)
    return results


def fit_passes(traces, variant, j):
    # PolicyIK 13 uses motor velocity. A reversal within one pass must not
    # provide evidence for the opposite pass, even when refitting a CSV.
    forward, reverse = traces
    pos, neg = forward.dq > 0., reverse.dq < 0.
    result = fit_ripple(np.concatenate((forward.q[pos], reverse.q[neg])),
                        np.concatenate((forward.dq[pos], reverse.dq[neg])),
                        np.concatenate((forward.residual[pos], reverse.residual[neg])),
                        variant, j)
    text = "  ".join(f"k={k} 幅值 {math.hypot(c,s):.3f} Nm" for k, c, s in result.terms)
    print(f"J{j+1}  {text or '无可靠谐波'}  R² {result.r2:.3f}  "
          f"残差 {result.rms_before:.3f} → {result.rms_after:.3f} Nm", flush=True)
    return result


def friction_stage(ctrl, profile, paths, estimates, log):
    """2A. Reuse the selected fast trace, then validate Coulomb compensation."""
    print("阶段 2A   齿槽倍率、相位提前量和双速摩擦", flush=True)
    for j, (sweeps, _) in paths.items():
        estimate_j = estimates[j]
        by_name = {s.name: s for s in sweeps}

        def take(name):
            return log.take(ctrl, by_name[name], "2A")

        if "off" in by_name:
            ctrl.switch(profile.edit(j, ripple_scale=0., ripple_lead_s=0.))
            baseline = fast = take("off")
            scale, lead = 0., 0.
            for level in PROBE_LEVELS:
                ctrl.switch(profile.edit(j, ripple_scale=level, ripple_lead_s=0.))
                trial = log.take(ctrl, by_name["on"], f"2A_{int(100*level)}")
                lock = analyze_pair(baseline.lockin, trial.lockin, ctrl._drive.terms[j], probe_scale=level)
                log.note("lockin", axis=j+1, probe=level, **asdict(lock))
                if not lock.improves:
                    print(f"J{j+1} 响应弱或错相，停止升档并关闭该轴齿槽补偿。")
                    break
                if min(lock.scales) > 0 and level < max(lock.scales):
                    continue
                limited = tuple(min(level, s) for s in lock.scales)
                scale = limited[0] if len(set(limited)) == 1 else limited
                lead = lock.lead_s
                if np.mean(limited) >= level/2:
                    fast = trial
                break
            profile = profile.edit(j, ripple_scale=scale, ripple_lead_s=lead)
            ctrl.switch(profile)
            print(f"J{j+1} 齿槽倍率 {scale}，提前 {lead*1e3:.1f} ms", flush=True)
            slow = take("slow")
        else:
            slow, fast = take("slow"), take("fast")
        result = friction_fit(np.r_[slow.sliding, fast.sliding], np.r_[slow.residual, fast.residual],
                              estimate_j.fc, estimate_j.motor.effort)
        log.note("friction", axis=j+1, **asdict(result))
        print(f"J{j+1}  Fc {result.fc_mean:.3f} Nm，偏置 {result.bias_nm:+.3f} Nm，"
              f"摩擦倍率 {result.scale:.2f}  {' '.join(result.warnings)}", flush=True)
        profile = profile.edit(j, friction_scale=result.scale)
        ctrl.switch(profile)
    return profile


def gains_stage(ctrl, profile, paths, estimates, from_current, log):
    print("阶段 2B   逐轴 Kp / Kd 闭环比较", flush=True)
    for j, (_, sweeps) in paths.items():
        if not sweeps:
            continue
        e = estimates[j]
        original = (profile.kp[j], profile.kd[j])

        def evaluate(pair, stage):
            # Change only the axis under test. Other axes keep their most
            # recently accepted gains rather than untested stage-1 guesses.
            ctrl.switch(profile.edit(j, kp=pair[0], kd=pair[1]), duration=.10)
            for sweep in sweeps:
                tr = log.take(ctrl, sweep, "2B_" + stage)
                score = score_trial(tr.t, tr.ref, tr.q, tr.dq, tr.tau, e.lever)
                log.note("score", axis=j+1, stage=stage, kp=pair[0], kd=pair[1],
                         speed=sweep.speed_deg_s, **asdict(score))
                print(f"  抖动代价 {score.cost:.3f}  跟踪 RMS {score.rms_deg:.3f}°  "
                      f"高频 {score.high_mm:.3f} mm", flush=True)
                yield score

        def reject(pair, stage, reason):
            log.note("rejected", axis=j+1, stage=stage, gains=pair, reason=reason)
            print(f"J{j+1} 跳过 {pair}，{reason}", flush=True)

        selected, before, after = search_gains(e, original, evaluate, from_current=from_current,
                                                rejected=reject)
        profile = profile.edit(j, kp=selected[0], kd=selected[1])
        ctrl.switch(profile)
        baseline = original if e.allows(*original) else (e.kp, e.kd)
        log.note("chosen", axis=j+1, original=original, baseline=baseline, selected=selected,
                 before=before, after=after)
        print(f"J{j+1} 选用 Kp/Kd {selected[0]:g}/{selected[1]:g}，"
              f"代价 {before:.3f} → {after:.3f}", flush=True)
    return profile


def tune(ctrl, paths, estimates, args, log):
    profile = ctrl.profile
    if not args.skip_friction:
        profile = friction_stage(ctrl, profile, paths, estimates, log)
    if not args.skip_gains:
        profile = gains_stage(ctrl, profile, paths, estimates, args.from_current, log)
    ctrl.check_phase()
    ctrl.switch(profile)
    return ctrl.check(profile)
