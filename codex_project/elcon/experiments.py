"""Validation selection, paired held-out trials and independent diagnostics."""

import json
import time

import numpy as np
import pandas as pd
from scipy.signal import welch

from .config import CFG, MASTER_SEED, VERSION
from .control import (FLEX_METHODS, MAIN_METHODS, MAIN_SCENARIOS, ORACLE_METHOD,
                      PRIMARY_DYNAMIC_SCENARIOS, simulate_closed_loop)
from .identify import FEATURE_NAMES, RolloutRejected, generate_all_data, generate_identification_rollout
from .io import digest, save_arrays, stack_records, write_csv, write_json
from .metrics import (FIXED, ORDINARY, PROPOSED, paired_statistics, posthoc_best_fixed,
                      scientific_gates, summarize_control, validation_score, vector_rms)

NUMERICAL_TERMINATIONS = {
    "nonfinite_state", "nonfinite_acceleration", "qp_failure", "controller_catenary_failure",
    "true_catenary_failure", "dob_catenary_failure", "nominal_log_catenary_failure", "invalid_command",
    "nonfinite_force", "nonfinite_feature", "oracle_catenary_failure",
}


def run_probe(root):
    selection_path = root/"probe_selection.json"
    if selection_path.exists():
        selected = json.loads(selection_path.read_text(encoding="utf-8"))
        return selected["crossover_Hz"], pd.read_csv(root/"tables"/"validation_excitation_map_summary.csv")
    attempts, spectra = [], []
    epsilon = CFG["probe_ratio_epsilon_N"]
    dt = CFG["dt"]
    for fi, frequency in enumerate(CFG["probe_frequencies_Hz"]):
        for j in range(CFG["probe_seeds"]):
            seed = MASTER_SEED + 300000 + fi*100 + j
            row = dict(frequency_Hz=frequency, seed=seed, status="accepted", reason="", rejected_step=-1)
            try:
                rr = generate_identification_rollout(
                    seed, "probe", round(CFG["probe_seconds"]/dt), dt, "multisine", "intermediate",
                    freq_scale=.75, excitation_band=(frequency,frequency), initial_modal_amp=0,
                )
            except RolloutRejected as exc:
                row.update(status="rejected", reason=exc.reason, rejected_step=exc.step)
                row.update({f"rejection_{k}": v for k,v in exc.metrics.items()})
            else:
                raw = rr["raw"]
                labels = {k:rr[f"ywrench_{k}"] for k in ("param","dynamic","total")}
                save_arrays(root/"data"/"probe"/f"{seed}.npz", **raw, **labels,
                            state=rr["state"], features=rr["features"], hidden_params=rr["hidden_params"])
                for key, values in labels.items():
                    row[f"{key}_force_rms_N"] = vector_rms(values[:,:3])
                    row[f"{key}_moment_rms_Nm"] = vector_rms(values[:,3:])
                total = row["total_force_rms_N"]
                row.update(dynamic_fraction=row["dynamic_force_rms_N"]/max(total,epsilon),
                           denominator_floored=int(total < epsilon),
                           max_condition=rr["diagnostics"]["max_condition"],
                           qp_slack_p95=np.quantile(raw["qp_normalized_slack"],.95),
                           qp_active_mean=np.mean(raw["qp_active_fraction"]),
                           cat_residual_max_m=max(raw["cat_true_residual_m"].max(),raw["cat_nom_residual_m"].max()))
                f, psd = welch(labels["dynamic"][:,:3], fs=1/dt, axis=0,
                               nperseg=min(256,len(labels["dynamic"])))
                _, ref_psd = welch(raw["a_ref"], fs=1/dt, axis=0, nperseg=min(256,len(labels["dynamic"])))
                _, true_psd = welch(raw["a"], fs=1/dt, axis=0, nperseg=min(256,len(labels["dynamic"])))
                spectral = {"frequency_Hz":f, "ref_acceleration_psd":ref_psd, "actual_acceleration_psd":true_psd}
                for key, value in labels.items():
                    _, density = welch(value, fs=1/dt, axis=0, nperseg=min(256,len(value)))
                    spectral[f"{key}_wrench_psd"] = density
                save_arrays(root/"data"/"probe_spectra"/f"{seed}.npz", **spectral)
                tension = rr["features"][:,:,11]
                row.update(command_tension_min_N=tension.min(), command_tension_max_N=tension.max(),
                           command_tension_rate_rms_N_s=np.sqrt(np.mean((np.diff(tension,axis=0)/dt)**2)),
                           l2_endpoint_min_N=np.linalg.norm(raw["F_dynamic"],axis=2).min(),
                           l2_endpoint_max_N=np.linalg.norm(raw["F_dynamic"],axis=2).max(),
                           modal_displacement_max_m=np.linalg.norm(raw["q"],axis=-1).max(),
                           modal_speed_max_m_s=np.linalg.norm(raw["qd"],axis=-1).max())
                for cable, f1 in enumerate(raw["f1_Hz"].T,1):
                    spectra.append(dict(seed=seed, excitation_Hz=frequency, cable=cable,
                        f1_p05_Hz=np.quantile(f1,.05), f1_median_Hz=np.median(f1), f1_p95_Hz=np.quantile(f1,.95),
                        dynamic_force_peak_Hz=f[np.argmax(psd.sum(axis=1))],
                        ref_acceleration_peak_Hz=f[np.argmax(ref_psd.sum(axis=1))],
                        actual_acceleration_peak_Hz=f[np.argmax(true_psd.sum(axis=1))]))
            attempts.append(row)
    trials = pd.DataFrame(attempts)
    write_csv(root/"tables"/"validation_excitation_map.csv", trials)
    if not spectra:
        raise RuntimeError("No accepted Experiment A probe")
    write_csv(root/"tables"/"probe_modal_context.csv", pd.DataFrame(spectra))
    summary = trials.groupby("frequency_Hz").agg(
        dynamic_fraction_median=("dynamic_fraction","median"),
        dynamic_force_rms_N_median=("dynamic_force_rms_N","median"),
        total_force_rms_N_median=("total_force_rms_N","median"),
        parameter_force_rms_N_median=("param_force_rms_N","median"),
        accepted=("status",lambda x: (x=="accepted").sum()),
        rejected=("status",lambda x: (x=="rejected").sum()),
        denominator_floored=("denominator_floored","sum"),
    ).reset_index()
    write_csv(root/"tables"/"validation_excitation_map_summary.csv", summary)
    selection = summary[(summary.dynamic_fraction_median >= .50) & (summary.dynamic_force_rms_N_median >= 5)]
    crossover = float(selection.frequency_Hz.iloc[0]) if len(selection) else CFG["probe_fallback_Hz"]
    write_json(root/"probe_selection.json", dict(crossover_Hz=crossover, used_frozen_fallback=selection.empty,
                                                 denominator_floor_N=epsilon))
    return crossover, summary


def identification_data(root):
    cache = root/"data"/"identification.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as packed:
            bundles = {}
            for name in packed.files:
                split, key = name.split("__", 1)
                value = packed[name]
                bundles.setdefault(split,{})[key] = value.item() if value.ndim == 0 else value
    else:
        bundles, summary = generate_all_data(root, save_arrays)
        write_csv(root/"tables"/"dataset_summary.csv", summary)
        save_arrays(cache, **{f"{s}__{k}":v for s,b in bundles.items() for k,v in b.items()})
    audit = pd.read_csv(root/"tables"/"dataset_rollout_audit.csv")
    if audit.candidate_seed.duplicated().any():
        raise RuntimeError("Identification seed leakage")
    accepted = audit[audit.status=="accepted"]
    for split, bundle in bundles.items():
        if (accepted.split==split).sum() != bundle["n_traj"]:
            raise RuntimeError(f"Invalid trajectory index for {split}")
        arrays = [v for v in bundle.values() if isinstance(v,np.ndarray)]
        if not all(np.isfinite(a).all() for a in arrays):
            raise RuntimeError(f"Nonfinite identification dataset: {split}")
        np.testing.assert_allclose(bundle["ywrench_total"], bundle["ywrench_param"]+bundle["ywrench_dynamic"],
                                   rtol=1e-6, atol=3e-5)
        np.testing.assert_array_equal(bundle["ywrench"], bundle["ywrench_dynamic"])
    dec = []
    for split, bundle in bundles.items():
        for key in ("param","dynamic","total"):
            y = bundle[f"ywrench_{key}"]
            dec.append(dict(split=split, component=key, force_rms_N=vector_rms(y[:,:3]),
                            moment_rms_Nm=vector_rms(y[:,3:])))
    write_csv(root/"tables"/"residual_decomposition.csv", pd.DataFrame(dec))
    write_csv(root/"tables"/"hidden_parameter_rollout_audit.csv", accepted)
    tr = bundles["train"]["features"]
    write_csv(root/"tables"/"training_feature_ranges.csv", pd.DataFrame(dict(
        feature=FEATURE_NAMES, min=tr.min(axis=(0,1)), max=tr.max(axis=(0,1)),
        mean=tr.mean(axis=(0,1)), std=tr.std(axis=(0,1)))))
    return bundles


def read_episode(path):
    strings = ["method","scenario","termination_reason","termination_detail","controller_structure"]
    frame = pd.read_csv(path,keep_default_na=False,dtype={key:str for key in strings})
    numeric = frame.columns.difference(strings)
    frame[numeric] = frame[numeric].replace("",np.nan).apply(pd.to_numeric)
    return frame


def episode(root, block, scenario, seed, method, model_seed, dob, crossover, infer, *,
            label=None, seconds=None, warmup=None):
    label = label or method
    stem = root/"data"/block/scenario/f"{seed}_{label}"
    log_path = stem.with_name(stem.name+".csv.gz")
    raw_path = stem.with_name(stem.name+".npz")
    commit_path = stem.with_name(stem.name+".commit.json")
    if commit_path.exists():
        record = json.loads(commit_path.read_text(encoding="utf-8"))
        if any(digest(p) != record["sha256"][p.name] for p in (raw_path,log_path)):
            raise RuntimeError(f"Committed episode failed verification: {stem}")
        frame = read_episode(log_path)
    else:
        raw = []
        start = time.perf_counter()
        frame = simulate_closed_loop(method, scenario, seed, model_seed, dob, crossover,
                                     seconds, warmup, infer=infer, raw=raw, diagnostic=block=="oracle_headroom")
        frame["method"] = label
        frame["controller_structure"] = method
        frame["dob_cutoff_Hz"] = dob
        frame["gru_highpass_cutoff_Hz"] = crossover if method == PROPOSED else np.nan
        frame["episode_wall_s"] = time.perf_counter()-start
        save_arrays(raw_path, **stack_records(raw))
        write_csv(log_path, frame)
        write_json(commit_path,dict(block=block,scenario=scenario,trial=seed,method=label,
            completed=bool(frame.episode_completed.iloc[0]),reason=frame.termination_reason.iloc[-1],
            sha256={p.name:digest(p) for p in (raw_path,log_path)}))
    if frame.termination_reason.iloc[-1] in NUMERICAL_TERMINATIONS:
        raise RuntimeError(f"Numerical termination in {log_path}: {frame.termination_reason.iloc[-1]}")
    return frame


def validation(root, crossover, infer):
    selection_path = root/"frozen_selection.json"
    if selection_path.exists():
        selected = json.loads(selection_path.read_text(encoding="utf-8"))
        return selected["dob_cutoff_Hz"], selected["best_fixed_method"]
    rows = []
    seconds, warmup = min(5.,CFG["control_seconds"]), min(.5,CFG["warmup_seconds"])

    def score(block, label, method, seed_offset, dob):
        scores = []
        for j in range(CFG["validation_trials"]):
            for si, sc in enumerate(ORDINARY):
                seed = MASTER_SEED + seed_offset + si*1000 + j
                model_seed = CFG["model_seeds"][j % len(CFG["model_seeds"])]
                frame = episode(root, block, sc, seed, method, model_seed, dob, crossover, infer,
                                label=label, seconds=seconds, warmup=warmup)
                value = validation_score(frame)
                scores.append(value)
                rows.append(dict(block=block, candidate=label, scenario=sc, seed=seed, score=value,
                                 completed=int(frame.episode_completed.iloc[0])))
        return float(np.mean(scores))

    dob_rows = [dict(cutoff_Hz=fc, validation_score=score("tune_dob", f"dob_{fc:g}Hz", "dob_qp",410000,fc))
                for fc in CFG["dob_candidates_Hz"]]
    dob = min(dob_rows, key=lambda row:row["validation_score"])["cutoff_Hz"]
    fixed_rows = [dict(method=m, validation_score=score("tune_fixed",m,m,450000,dob)) for m in FIXED]
    fixed = min(fixed_rows, key=lambda row:row["validation_score"])["method"]
    tuning = pd.DataFrame(dob_rows)
    write_csv(root/"tables"/"dob_validation_tuning.csv", tuning.assign(selected=tuning.cutoff_Hz==dob))
    methods = pd.DataFrame(fixed_rows)
    write_csv(root/"tables"/"fixed_baseline_validation_selection.csv", methods.assign(selected=methods.method==fixed))
    write_csv(root/"tables"/"validation_scores_by_trial.csv", pd.DataFrame(rows))
    write_json(root/"frozen_selection.json", dict(dob_cutoff_Hz=dob, crossover_Hz=crossover,
               best_fixed_method=fixed, composite_dob_cutoff_Hz=crossover,
               neutral_primary_comparator=CFG["neutral_primary_comparator"],
               selection_uses_held_out=False))
    return dob, fixed


def control_trials(root, dob, crossover, infer, max_new_pairs=None):
    rows = []
    new_pairs = 0
    for si, scenario in enumerate(MAIN_SCENARIOS):
        for trial in range(CFG["control_trials"]):
            seed = MASTER_SEED + 700000 + si*1000 + trial
            model_seed = CFG["model_seeds"][trial % len(CFG["model_seeds"])]
            folder = root/"data"/"test"/scenario
            already_done = all((folder/f"{seed}_{m}.commit.json").exists() for m in MAIN_METHODS)
            if not already_done and max_new_pairs is not None and new_pairs >= max_new_pairs:
                return None
            new_pairs += int(not already_done)
            for method in MAIN_METHODS:
                if trial == 0 or (trial+1)%5 == 0:
                    print(f"PAPER/verification test {scenario} {trial+1}/{CFG['control_trials']} {method}", flush=True)
                frame = episode(root, "test", scenario, seed, method, model_seed,
                                crossover if method == PROPOSED else dob, crossover, infer)
                rows.append(summarize_control(frame))
    return pd.DataFrame(rows)


def oracle_diagnostics(root, infer, dob, crossover):
    rows = []
    comparators = ("residual_qp","catenary_qp")
    for si, scenario in enumerate(PRIMARY_DYNAMIC_SCENARIOS):
        for trial in range(CFG["diagnostic_trials"]):
            seed = MASTER_SEED + 960000 + si*1000 + trial
            model_seed = CFG["model_seeds"][trial % len(CFG["model_seeds"])]
            for method in (ORACLE_METHOD,*comparators):
                frame = episode(root,"oracle_headroom",scenario,seed,method,model_seed,dob,crossover,infer)
                rows.append(summarize_control(frame))
    outcomes = pd.DataFrame(rows)
    stats, pairs = paired_statistics(outcomes, proposed=ORACLE_METHOD, comparators=comparators,
                                    scenarios=PRIMARY_DYNAMIC_SCENARIOS)
    write_csv(root/"tables"/"diagnostic_oracle_by_trial.csv",outcomes.assign(source_version=VERSION))
    write_csv(root/"tables"/"diagnostic_oracle_comparisons.csv",stats)
    write_csv(root/"tables"/"diagnostic_oracle_pairs.csv",pairs)


def diagnostics(root, infer, dob, crossover):
    """Separate seeds and outputs. These runs never enter PAPER hypothesis testing."""
    oracle_diagnostics(root, infer, dob, crossover)
    rows, sensitivity, comparisons = [], [], []
    for si, scenario in enumerate(("transition_chirp","fast_dynamics","mixed_disturbance")):
        for trial in range(CFG["diagnostic_trials"]):
            seed = MASTER_SEED + 900000 + si*1000 + trial
            model_seed = CFG["model_seeds"][trial % len(CFG["model_seeds"])]
            for label, method, cutoff in [
                ("composite_dob_2p5",PROPOSED,2.5), ("composite_dob_1p0",PROPOSED,1.),
                ("dob_only_2p5","dob_qp",2.5), ("dob_only_1p0","dob_qp",1.),
            ]:
                frame = episode(root,"cutoff_ablation",scenario,seed,method,model_seed,cutoff,2.5,infer,label=label)
                rows.append(summarize_control(frame))
            if trial:
                continue
            if scenario == "mixed_disturbance":
                continue
            seed = MASTER_SEED + 930000 + si*1000
            original = {key:CFG[key] for key in ("dt","controller_divisor","n_modes_ref")}
            for label, dt, modes in [("base",.01,8),("half_step",.005,8),("more_modes",.01,10)]:
                try:
                    CFG.update(dt=dt,controller_divisor=round(CFG["controller_dt"]/dt),n_modes_ref=modes)
                    frame = episode(root,"coupled_sensitivity",scenario,seed,"catenary_qp",model_seed,dob,crossover,infer,label=label)
                    row = summarize_control(frame)
                    sensitivity.append(dict(**row, dt_s=dt, modes=modes, source_version=VERSION))
                finally:
                    CFG.update(original)
    ablation = pd.DataFrame(rows)
    write_csv(root/"tables"/"diagnostic_cutoff_ablation.csv", ablation.assign(source_version=VERSION))
    for label, baseline in [("composite_dob_1p0","composite_dob_2p5"),
                            ("dob_only_2p5","dob_only_1p0"), ("composite_dob_1p0","dob_only_1p0")]:
        _, pairs = paired_statistics(ablation, proposed=label, comparators=[baseline],
                                     scenarios=["transition_chirp","fast_dynamics","mixed_disturbance"])
        comparisons.append(pairs)
    write_csv(root/"tables"/"diagnostic_cutoff_pairs.csv", pd.concat(comparisons, ignore_index=True))
    write_csv(root/"tables"/"diagnostic_coupled_sensitivity.csv", pd.DataFrame(sensitivity))
    causal = []
    for path in sorted((root/"data"/"test").glob("*/*.npz")):
        method = path.stem.split("_",1)[1]
        if method not in FLEX_METHODS:
            continue
        with np.load(path) as raw:
            if len(raw["step"]):
                idx = (raw["step"]>=0) & raw["controller_update"]
                truth, pred = raw["true_dynamic"][idx], raw["raw_gru"][idx]
                causal.append(dict(scenario=path.parent.name,method=method,trial=int(path.stem.split("_",1)[0]),
                    updates=int(idx.sum()), force_rmse_N=vector_rms((pred-truth)[:,:3]),
                    moment_rmse_Nm=vector_rms((pred-truth)[:,3:]),zero_force_rmse_N=vector_rms(truth[:,:3]),
                    f1_median_Hz=np.median(raw["f1_Hz"][idx]) if idx.any() else np.nan))
    causal_columns = ["scenario","method","trial","updates","force_rmse_N","moment_rmse_Nm","zero_force_rmse_N","f1_median_Hz"]
    write_csv(root/"tables"/"diagnostic_gru_closed_loop.csv", pd.DataFrame(causal, columns=causal_columns))


def analyze(root, metrics, pred, probe, fixed):
    write_csv(root/"tables"/"control_metrics_by_trial.csv", metrics)
    write_csv(root/"tables"/"control_completion_rates.csv", metrics.groupby(["scenario","method"]).episode_completed
              .agg(["sum","count","mean"]).rename(columns={"sum":"completed","count":"attempted","mean":"completion_rate"}).reset_index())
    completed = metrics[metrics.episode_completed==1]
    columns = ["primary_pos_rmse","pos_rmse","pos_p95","ori_rmse_deg","vibration_bandpower_m2","tension_rate_rms_Nps"]
    summary = completed.groupby(["scenario","method"])[columns].mean()
    failure_aware = metrics.groupby(["scenario","method"]).failure_aware_pos_rmse.mean()
    write_csv(root/"tables"/"control_summary.csv", summary.join(failure_aware,how="outer").reset_index())
    stats, pairs = paired_statistics(metrics)
    write_csv(root/"tables"/"paired_control_statistics.csv",stats)
    write_csv(root/"tables"/"paired_trial_differences.csv",pairs)
    write_csv(root/"tables"/"primary_best_fixed_statistics.csv",
              stats[(stats.outcome=="primary_pos_rmse") & (stats.comparator==fixed)])
    write_csv(root/"tables"/"oracle_best_fixed_gap.csv",posthoc_best_fixed(metrics))
    gates = scientific_gates(metrics,pred,probe,stats,pairs,fixed)
    write_csv(root/"tables"/"acceptance_gates.csv",gates)
    return gates

