"""Tracking, PSD and paired statistics recomputable from exported samples."""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import trapezoid
from scipy.signal import welch

from .config import CFG, MASTER_SEED
from .control import MAIN_METHODS, MAIN_SCENARIOS, PRIMARY_DYNAMIC_SCENARIOS
from .physics import CATENARY_ENDPOINT_TOL_M, TMAX, TMAX_HARDWARE, TMIN

PROPOSED = MAIN_METHODS[-1]
FIXED = MAIN_METHODS[:-1]
ORDINARY = MAIN_SCENARIOS[:-1]


def rms(values):
    a = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(a*a))) if a.size else np.nan


def vector_rms(values):
    return rms(np.linalg.norm(values, axis=-1))


def validation_score(frame):
    if not frame.episode_completed.iloc[0]:
        return 10.0
    return rms(frame.pos_error) + 0.12*rms(frame.ori_error_rad)


def bandpower_xyz(frame, band, dt=None):
    x = frame[["ex", "ey", "ez"]].to_numpy(float)
    x = x[np.isfinite(x).all(axis=1)]
    if len(x) < 32:
        return np.nan
    f, psd = welch(x, axis=0, fs=1/(dt or CFG["dt"]), nperseg=min(256, len(x)))
    selected = (f >= band[0]) & (f <= band[1])
    return float(trapezoid(psd[selected].sum(axis=1), f[selected])) if selected.sum() >= 2 else 0.0


def summarize_control(frame, expected=None, dt=None):
    dt = CFG["dt"] if dt is None else dt
    expected = round(CFG["control_seconds"]/dt) if expected is None else expected
    first = frame.iloc[0]
    g = frame[frame.step >= 0]
    upd = g[g.controller_update == 1]
    scenario = first.scenario
    tension_cols = [f"T{i}" for i in range(1, 9)]
    T = g[tension_cols].to_numpy(float)
    cmd = upd[tension_cols].to_numpy(float)
    pe = g.pos_error
    missing = expected - len(g)
    if missing < 0 or g.step.duplicated().any() or not np.isfinite(pe).all():
        raise ValueError("Invalid tracking samples")
    primary = pe[g.time_s >= CFG["transition_primary_start_s"]] if scenario == "transition_chirp" else pe
    tmax = CFG["stress_Tmax_N"] if scenario == "boundary_constraints" else TMAX
    violation = (T < TMIN-1e-8) | (T > tmax+1e-8)
    sl = upd.qp_slack_norm
    timing = upd.controller_time_us
    row = dict(
        scenario=scenario, method=first.method, trial=int(first.trial), model_seed=int(first.model_seed),
        episode_completed=int(first.episode_completed), completion_fraction=float(first.completion_fraction),
        termination_reason=frame.termination_reason.fillna("").iloc[-1],
        observed_steps=len(g), missing_steps=missing,
        pos_rmse=rms(pe), primary_pos_rmse=rms(primary),
        failure_aware_pos_rmse=np.sqrt((np.dot(pe, pe)+missing*CFG["failure_penalty_position_m"]**2)/expected),
        pos_p95=pe.quantile(.95), pos_max=pe.max(), ori_rmse_deg=np.rad2deg(rms(g.ori_error_rad)),
        vibration_bandpower_m2=bandpower_xyz(g, CFG["dynamic_band_Hz"], dt),
        tension_rate_rms_Nps=rms(np.diff(cmd, axis=0)/(dt*CFG["controller_divisor"])) if len(cmd)>2 else np.nan,
        cmd_tension_min=T.min() if T.size else np.nan, cmd_tension_max=T.max() if T.size else np.nan,
        actual_tension_min=g.actual_tmin.min(), actual_tension_max=g.actual_tmax.max(),
        command_bound_violation_rate=violation.mean() if T.size else np.nan,
        active_bound_fraction=upd.qp_active_fraction.mean(),
        qp_slack_mean=sl.mean(), qp_slack_p95=sl.quantile(.95), qp_slack_max=sl.max(),
        controller_time_mean_us=timing.mean(), controller_time_p95_us=timing.quantile(.95),
        slow_comp_force_mean=g.slow_comp_force_norm.mean(), fast_comp_force_mean=g.fast_comp_force_norm.mean(),
        true_dynamic_force_mean=upd.true_dynamic_force_norm.mean(),
        compensation_saturation_fraction=g.compensation_saturated.mean(), modal_slope_max=g.modal_slope_max.max(),
        wrench_cond_max=g.wrench_cond.max(), true_catenary_max_residual_m=g.true_catenary_max_residual_m.max(),
    )
    for key, operation in [("l2_endpoint_tmin", "min"), ("l2_endpoint_tmax", "max")]:
        if key in g:
            row[key] = getattr(g[key], operation)()
    for key in ("total_update_time_us","held_history_time_us"):
        if key in g:
            row[f"{key}_p95"] = g[key].quantile(.95)
    for key in ("l2_endpoint_outside_command_envelope_fraction", "l2_endpoint_above_rating_fraction",
                "actual_wrench_error_norm"):
        if key in g:
            row[f"{key}_mean"] = g[key].mean()
    for key in ("gru_inference_total_us", "gru_inference_max_us"):
        if key in upd:
            row[f"{key}_p95"] = upd[key].quantile(.95)
    for key in ("episode_wall_s", "qp_attempts_episode", "qp_failures_episode", "termination_step"):
        if key in first:
            row[key] = first[key]
    if "qp_status" in upd:
        for code in (-1, 0, 1, 2, 3):
            row[f"final_qp_status_{code}_updates"] = int((upd.qp_status == code).sum())
    return row


def metric_rows(y, p, model, split, seed, trajectories=None):
    e = p-y
    row = dict(model=model, split=split, seed=seed,
               force_vector_rmse_N=vector_rms(e[:,:3]), moment_vector_rmse_Nm=vector_rms(e[:,3:]))
    for name, values in [("force", slice(0,3)), ("moment", slice(3,6))]:
        target_rms = vector_rms(y[:,values])
        predicted_rms = vector_rms(p[:,values])
        row[f"{name}_target_vector_rms"] = target_rms
        row[f"{name}_predicted_vector_rms"] = predicted_rms
        row[f"{name}_magnitude_capture_ratio"] = predicted_rms/target_rms if target_rms else np.nan
    for j, name in enumerate(["Fx", "Fy", "Fz", "Mx", "My", "Mz"]):
        row[f"{name}_rmse"] = rms(e[:,j])
        row[f"{name}_mae"] = np.abs(e[:,j]).mean()
        row[f"{name}_bias"] = e[:,j].mean()
        if trajectories is not None:
            correlations = []
            for trajectory in np.unique(trajectories):
                mask = trajectories == trajectory
                a, b = y[mask,j], p[mask,j]
                if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0:
                    correlations.append(np.corrcoef(a,b)[0,1])
            row[f"{name}_mean_trajectory_r"] = np.mean(correlations) if correlations else np.nan
            row[f"{name}_correlation_trajectories"] = len(correlations)
    return row


def bootstrap_ci(values, B, seed):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (B, len(x)), replace=True).mean(axis=1)
    return tuple(np.quantile(means, [.025, .975]))


def holm(p):
    p = np.nan_to_num(np.asarray(p, float), nan=1.0)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adjusted


def signed_test(difference, alternative):
    if len(difference) < 5:
        return np.nan, np.nan
    if np.all(difference == 0):
        return 0., 1.
    result = stats.wilcoxon(difference, alternative=alternative)
    return float(result.statistic), float(result.pvalue)


def paired_statistics(metrics, proposed=PROPOSED, comparators=FIXED, scenarios=ORDINARY,
                      outcomes=("primary_pos_rmse", "failure_aware_pos_rmse")):
    tables, pairs = [], []
    for outcome in outcomes:
        eligible = metrics[metrics.episode_completed == 1] if outcome != "failure_aware_pos_rmse" else metrics
        for scenario in scenarios:
            subset = eligible[eligible.scenario == scenario]
            pivot = subset.pivot(index="trial", columns="method", values=outcome)
            for comparator in comparators:
                pair = pivot.reindex(columns=[comparator, proposed]).dropna()
                baseline = pair[comparator].to_numpy(float)
                treatment = pair[proposed].to_numpy(float)
                difference = baseline-treatment
                rel = np.divide(100*difference, baseline, out=np.full_like(difference, np.nan), where=baseline != 0)
                context = dict(scenario=scenario, comparator=comparator, proposed=proposed, outcome=outcome)
                for trial, b, t, diff, pct in zip(pair.index, baseline, treatment, difference, rel):
                    pairs.append(dict(**context, trial=trial, baseline_m=b, proposed_m=t,
                                      difference_m=diff, relative_improvement_pct=pct))
                seed = MASTER_SEED + len(tables)
                lo, hi = bootstrap_ci(rel, CFG["bootstrap_resamples"], seed)
                dlo, dhi = bootstrap_ci(difference, CFG["bootstrap_resamples"], seed)
                w, pv = signed_test(difference, "greater")
                w2, pv2 = signed_test(difference, "two-sided")
                finite_rel = rel[np.isfinite(rel)]
                tables.append(dict(**context, n_pairs=len(pair), n_relative_pairs=len(finite_rel),
                    mean_relative_improvement_pct=finite_rel.mean() if len(finite_rel) else np.nan,
                    ratio_of_matched_means_improvement_pct=100*difference.mean()/baseline.mean()
                        if len(baseline) and baseline.mean() else np.nan,
                    ci95_low_pct=lo, ci95_high_pct=hi,
                    mean_signed_difference_m=difference.mean() if len(difference) else np.nan,
                    median_signed_difference_m=np.median(difference) if len(difference) else np.nan,
                    signed_ci95_low_m=dlo, signed_ci95_high_m=dhi,
                    wilcoxon_W=w, p_raw=pv, wilcoxon_two_sided_W=w2, p_two_sided_raw=pv2))
    result = pd.DataFrame(tables)
    for _, group in result.groupby(["comparator","outcome"]):
        for p, adj in [("p_raw","p_holm"), ("p_two_sided_raw","p_two_sided_holm")]:
            result.loc[group.index, adj] = holm(group[p])
    columns = ["scenario","comparator","proposed","outcome","trial","baseline_m","proposed_m",
               "difference_m","relative_improvement_pct"]
    return result, pd.DataFrame(pairs, columns=columns)


def posthoc_best_fixed(metrics):
    complete = metrics[metrics.episode_completed == 1]
    rows = []
    for scenario in ORDINARY:
        pivot = complete[complete.scenario == scenario].pivot(index="trial", columns="method", values="primary_pos_rmse")
        common = pivot.reindex(columns=[*FIXED, PROPOSED]).dropna()
        best = common[FIXED].min(axis=1)
        rows.append(dict(scenario=scenario, n=len(common), oracle_best_fixed_mean=best.mean(),
                         proposed_mean=common[PROPOSED].mean(),
                         proposed_gap_to_oracle_pct=(100*(common[PROPOSED]-best)/best).mean()))
    return pd.DataFrame(rows)


def scientific_gates(metrics, pred, probe, summary, pairs, fixed):
    gates = []
    def add(name, passed, detail):
        gates.append(dict(gate=name, passed=bool(passed), detail=str(detail)))

    low = probe[probe.frequency_Hz <= 1].dynamic_fraction_median.median()
    high = probe[probe.frequency_Hz >= 3].dynamic_fraction_median.max()
    high_rms = probe[probe.frequency_Hz >= 3].dynamic_force_rms_N_median.max()
    add("slow_fast_physics_separation",
        low <= CFG["probe_dynamic_fraction_low_max"] and high >= CFG["probe_dynamic_fraction_high_min"]
        and high_rms >= CFG["probe_dynamic_rms_high_min_N"], (low, high, high_rms))
    pm = pred.groupby(["model","split"]).force_vector_rmse_N.mean()
    gr, zr = pm.loc["global_gru","ood_freq"], pm.loc["zero_dynamic_residual","ood_freq"]
    add("history_model_improves_fast_residual_prediction", gr <= .95*zr, (gr,zr))
    prop = metrics[(metrics.method == PROPOSED) & (metrics.episode_completed == 1)]
    ordinary = prop[prop.scenario.isin(ORDINARY)]
    stress = prop[prop.scenario == "boundary_constraints"]
    expected = CFG["control_trials"]*len(MAIN_SCENARIOS)
    add("proposed_all_trials_complete", len(prop) == expected, f"{len(prop)}/{expected}")
    active = stress.active_bound_fraction.mean()
    add("constraint_stress_activates_bounds", active > .01, active)
    for name, value, operator, threshold in [
        ("no_command_bound_violation", prop.command_bound_violation_rate.max(), np.less, 1e-12),
        ("actual_cables_taut", prop.actual_tension_min.min(), np.greater, 5.),
        ("actual_tension_below_rating", prop.actual_tension_max.max(), np.less, TMAX_HARDWARE),
        ("compensation_saturation_rare", ordinary.compensation_saturation_fraction.max(), np.less, .05),
        ("true_catenary_residual", prop.true_catenary_max_residual_m.max(), np.less, CATENARY_ENDPOINT_TOL_M),
        ("ordinary_qp_slack_p95", ordinary.qp_slack_p95.max(), np.less, CFG["ordinary_slack_p95_limit"]),
        ("controller_latency_50Hz", ordinary.controller_time_p95_us.max()/1000, np.less, CFG["controller_latency_limit_ms"]),
        ("boundary_latency_below_25ms", stress.controller_time_p95_us.max()/1000, np.less, CFG["boundary_latency_limit_ms"]),
    ]:
        add(name, operator(value, threshold), value)
    primary = summary[summary.outcome == "primary_pos_rmse"]
    fixed_rows = primary[primary.comparator == fixed].set_index("scenario")
    dob_rows = primary[primary.comparator == "dob_qp"].set_index("scenario")
    nominal = fixed_rows.loc["nominal","mean_relative_improvement_pct"]
    slow = dob_rows.loc["slow_uncertainty","mean_relative_improvement_pct"]
    add("nominal_non_degradation", nominal >= -CFG["nominal_max_degradation_pct"], nominal)
    add("slow_uncertainty_noninferior_to_dob", slow >= -CFG["slow_uncertainty_max_degradation_vs_dob_pct"], slow)
    dyn = fixed_rows.loc[PRIMARY_DYNAMIC_SCENARIOS]
    wins = (dyn.mean_relative_improvement_pct >= CFG["primary_dynamic_min_improvement_pct"]).sum()
    add("meaningful_dynamic_tracking_wins", wins >= CFG["required_dynamic_wins"], wins)
    pooled = pairs[(pairs.comparator == fixed) & (pairs.outcome == "primary_pos_rmse")
                   & pairs.scenario.isin(PRIMARY_DYNAMIC_SCENARIOS)].relative_improvement_pct
    lo, hi = bootstrap_ci(pooled, CFG["bootstrap_resamples"], MASTER_SEED+990)
    avg = pooled.mean()
    add("pooled_dynamic_tracking_gain", avg >= CFG["pooled_dynamic_min_improvement_pct"] and lo > 0, (avg,lo,hi))
    add("statistically_supported_dynamic_gain", (dyn.p_holm < .05).any(), dyn.p_holm.min())
    vibration = {}
    for scenario in PRIMARY_DYNAMIC_SCENARIOS:
        x = metrics[(metrics.scenario == scenario) & (metrics.episode_completed == 1)]
        v = x.pivot(index="trial", columns="method", values="vibration_bandpower_m2").reindex(columns=[fixed, PROPOSED]).dropna()
        denominator = v[fixed].where(v[fixed] != 0)
        vibration[scenario] = (100*(v[fixed]-v[PROPOSED])/denominator).mean()
    wins = sum(pct >= CFG["vibration_min_improvement_pct"] for pct in vibration.values())
    add("dynamic_band_vibration_reduction", wins >= CFG["required_vibration_wins"], vibration)
    return pd.DataFrame(gates)

