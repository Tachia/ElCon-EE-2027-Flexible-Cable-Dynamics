"""Manuscript evidence and deterministic results-archive layout."""

import json
from pathlib import Path

import pandas as pd

from .io import atomic, write_csv, write_json
from .metrics import PROPOSED, paired_statistics
from .physics import (ANCHORS, ATTACH, COM_NOM, EA_NOM, G, I_COM_NOM,
                      I_ORIGIN_NOM, M_NOM, MU_NOM, TMIN, TMAX, TREF, TMAX_HARDWARE)


def physics_config():
    return dict(frame="world; platform pose and moments about O", anchors_m=ANCHORS.tolist(),
        platform_attachments_m=ATTACH.tolist(), mass_kg=M_NOM, gravity_m_s2=G,
        body_com_offset_m=COM_NOM.tolist(), inertia_about_O_kg_m2=I_ORIGIN_NOM.tolist(),
        inertia_about_COM_kg_m2=I_COM_NOM.tolist(), cable_EA_N=EA_NOM, line_density_kg_m=MU_NOM,
        ordinary_command_limits_N=[TMIN,TMAX], reference_tension_N=TREF,
        cable_pull_rating_N=TMAX_HARDWARE, catenary_endpoint_tolerance_m=1e-5,
        qp_solver="SciPy lsq_linear, trf, tolerance 1e-8, max_iter 120",
        qp_force_scale_N=M_NOM*G, qp_moment_scale_Nm=M_NOM*G, qp_tension_scale_N=1000,
        actuator_model="nominal elastic command-to-rest-length map at each plant step")


def result_name(logical):
    path = Path(logical)
    if logical.startswith("figures/"):
        return "08_Figures/"+path.name
    if logical.startswith("source/"):
        return "11_Reproducibility/"+logical
    if logical.startswith("data/"):
        category = {
            "probe":"03_Experiment_A", "probe_spectra":"03_Experiment_A",
            "test":"04_Experiment_B", "identification":"05_GRU_Training",
            "identification.npz":"05_GRU_Training", "scalers.npz":"05_GRU_Training",
            "predictions.npz":"05_GRU_Training",
        }.get(path.parts[1],"06_Diagnostics")
        return category+"/"+logical
    if logical.startswith("models/"):
        return "05_GRU_Training/"+logical
    if logical.startswith("manuscript/"):
        return "09_Tables/"+logical
    if logical.startswith("tables/"):
        name = path.name
        if name=="verification_tests.csv":
            category = "02_Physics_Verification"
        elif name.startswith(("probe_", "validation_excitation")):
            category = "03_Experiment_A"
        elif name.startswith(("prediction_", "training_", "dataset_", "hidden_parameter")) or name=="residual_decomposition.csv":
            category = "05_GRU_Training"
        elif name.startswith("diagnostic_"):
            category = "06_Diagnostics"
        elif name in {"stage_timing.csv","completed_trials.csv","episode_failures.csv"}:
            category = "10_Logs_and_Environment"
        else:
            category = "07_Statistics"
        return category+"/"+logical
    if logical in {"experiment_config.json","robot_parameters.json","frozen_selection.json","probe_selection.json"}:
        return "01_Configurations/"+logical
    if logical in {"status.json","run_identity.json"} or logical.startswith("logs/"):
        return "10_Logs_and_Environment/"+logical
    return "11_Reproducibility/"+logical


def export_evidence(root, mode, metrics, pred, probe, fixed, gates, historical):
    manuscript = root/"manuscript"
    primary, _ = paired_statistics(metrics,outcomes=("primary_pos_rmse","vibration_bandpower_m2"))
    vibration = primary[primary.outcome=="vibration_bandpower_m2"].rename(columns={
        name:name+"2" for name in primary.columns if name.endswith("_m")})
    write_csv(root/"tables"/"paired_vibration_statistics.csv",vibration)
    dob = primary[(primary.comparator=="dob_qp") & (primary.outcome=="primary_pos_rmse")]
    compare = pd.read_csv(historical/"Historical_Tracking_Aggregations.csv")
    if mode=="PAPER":
        compare = compare.merge(dob[["scenario","n_pairs","mean_relative_improvement_pct",
            "ratio_of_matched_means_improvement_pct"]],on="scenario",how="left",suffixes=("_historical","_new"))
    write_csv(manuscript/"historical_tracking_comparison.csv",compare)
    history_probe = pd.read_csv(historical/"Historical_Frequency_Map.csv")
    probe_comparison = history_probe.merge(probe,on="frequency_Hz",how="outer",suffixes=("_historical","_new")) if mode=="PAPER" else history_probe
    write_csv(manuscript/"historical_frequency_comparison.csv",probe_comparison)

    prediction = pred.groupby(["model","split"],as_index=False)[["force_vector_rmse_N","moment_vector_rmse_Nm"]].mean()
    history_pred = pd.read_csv(historical/"Historical_Prediction_Recomputed.csv").groupby(["model","split"],as_index=False)[["force_vector_rmse_N","moment_vector_rmse_Nm"]].mean()
    pred_comparison = history_pred.merge(prediction,on=["model","split"],how="outer",suffixes=("_historical","_new")) if mode=="PAPER" else history_pred
    write_csv(manuscript/"historical_prediction_comparison.csv",pred_comparison)
    outcomes = metrics.copy()
    columns = ["primary_pos_rmse","pos_rmse","vibration_bandpower_m2"]
    outcomes.loc[outcomes.episode_completed!=1,columns] = float("nan")
    mechanics = outcomes.groupby(["scenario","method"],as_index=False).agg(
        completed=("episode_completed","sum"), attempted=("episode_completed","size"),
        completed_primary_rmse_m=("primary_pos_rmse","mean"), completed_full_rmse_m=("pos_rmse","mean"),
        failure_aware_rmse_m=("failure_aware_pos_rmse","mean"), completed_band_power_m2=("vibration_bandpower_m2","mean"),
        mean_slack_p95=("qp_slack_p95","mean"), mean_tension_rate_N_s=("tension_rate_rms_Nps","mean"),
        max_l2_endpoint_N=("l2_endpoint_tmax","max"), qp_failures=("qp_failures_episode","sum"),
        qp_attempts=("qp_attempts_episode","sum"),
        max_update_p95_us=("total_update_time_us_p95","max"), max_gru_call_p95_us=("gru_inference_max_us_p95","max"))
    write_csv(manuscript/"controller_outcomes.csv",mechanics)
    write_csv(manuscript/"dob_paired_tracking.csv",dob)
    oracle = pd.read_csv(root/"tables"/"diagnostic_oracle_comparisons.csv")
    write_csv(manuscript/"oracle_headroom.csv",oracle)
    integrity = pd.read_csv(root/"tables"/"verification_tests.csv")
    context = pd.read_csv(root/"tables"/"probe_modal_context.csv")
    crossover = json.loads((root/"probe_selection.json").read_text(encoding="utf-8"))
    failures = ", ".join(gates.loc[~gates.passed,"gate"]) or "none"
    lines = [f"# ElCon-EE 2027 experiment report ({mode})","",
             f"Scope is {'frozen simulation campaign' if mode=='PAPER' else 'reduced software verification'}."
             f" The five-controller comparison completed {int(metrics.episode_completed.sum())}/{len(metrics)} episodes."
             f" Physics preflight passed {int(integrity.passed.sum())}/{len(integrity)} checks.",
             "", "## RQ1 — Dynamic model contribution", "",
             f"Validation selected {crossover['crossover_Hz']:g} Hz. Fallback used = {crossover['used_frozen_fallback']}. "
             "The probes are feedback-tracked with injected micro-excitation and compare same-state modeled wrenches. "
             "The dimensionless norm ratio uses a 1e-9 N floor and can exceed one."]
    for row in probe.itertuples(index=False):
        lines.append(f"- {row.frequency_Hz:g} Hz, {row.accepted} accepted, {row.rejected} rejected, median ratio "
                     f"{row.dynamic_fraction_median:.3g} and dynamic force RMS {row.dynamic_force_rms_N_median:.3g} N.")
    near = context[context.excitation_Hz==2.5]
    if len(near):
        lines += ["", f"Against the 3.74 Hz nominal pose estimate, at 2.5 Hz the cable-wise median first modes span {near.f1_median_Hz.min():.3g}–"
                  f"{near.f1_median_Hz.max():.3g} Hz; the median actual acceleration and dynamic-force PSD peaks "
                  f"are {near.actual_acceleration_peak_Hz.median():.3g} and {near.dynamic_force_peak_Hz.median():.3g} Hz. "
                  "These values describe the simulated trajectories. They do not independently establish resonance."]
    lines += ["","## RQ2 — Prediction",""]
    for split, group in prediction.groupby("split"):
        vals = ", ".join(f"{r.model} {r.force_vector_rmse_N:.3g} N / {r.moment_vector_rmse_Nm:.3g} N·m"
                         for r in group.itertuples())
        lines.append(f"- {split}, force/moment vector RMSE averaged over model seeds: {vals}.")
    lines += ["","## RQ3 — Tracking versus DOB","",
              f"The validation-selected strongest fixed comparator was `{fixed}`. "
              "The neutral primary family is two-sided composite versus DOB across five ordinary scenarios.",
              "Positive differences favor compensation. Mean paired percentages and percentage from matched group means are separate columns."]
    for row in dob.itertuples():
        lines.append(f"- {row.scenario}, {row.n_pairs} complete pairs, {row.mean_relative_improvement_pct:+.3g}% "
                     f"[{row.ci95_low_pct:+.3g}, {row.ci95_high_pct:+.3g}], matched-group means "
                     f"{row.ratio_of_matched_means_improvement_pct:+.3g}%, two-sided Holm p={row.p_two_sided_holm:.3g}.")
    lines += ["","## RQ4 — Error band power",""]
    for row in vibration[vibration.comparator=="dob_qp"].itertuples():
        lines.append(f"- {row.scenario}, {row.n_pairs} complete pairs, mean paired 2.5–5.5 Hz power change "
                     f"{row.mean_relative_improvement_pct:+.3g}% in favor of the composite when positive.")
    lines += ["","The independent catenary sensitivity pilot assesses absolute band power. The effect of timestep "
              "on relative controller rankings remains unresolved.","","## RQ5 — Constraints and computation",""]
    proposed = mechanics[mechanics.method==PROPOSED]
    lines.append(f"The composite's maximum per-episode update p95 was {proposed.max_update_p95_us.max()/1000:.3g} ms. "
                 f"Across all methods the maximum dynamic platform-end tension was {mechanics.max_l2_endpoint_N.max():.3g} N. "
                 "Endpoint excursions against command bounds are separate from excursions against the cable pull rating. "
                 "The modeled cable interior supplies only quasi-static extrema. Latency describes this runtime.")
    stress = proposed[proposed.scenario=="boundary_constraints"].iloc[0]
    lines.append(f"In the boundary stress case the composite's mean of per-trial slack p95 values was "
                 f"{stress.mean_slack_p95:.3g}, mean command tension-rate RMS was "
                 f"{stress.mean_tension_rate_N_s:.3g} N/s, and largest single-call inference p95 was "
                 f"{stress.max_gru_call_p95_us/1000:.3g} ms. The test recorded {int(mechanics.qp_failures.sum())} "
                 f"failed QP solves out of {int(mechanics.qp_attempts.sum())} attempts.")
    bandwidth = pd.read_csv(root/"tables"/"diagnostic_cutoff_pairs.csv")
    bandwidth = bandwidth[(bandwidth.proposed=="composite_dob_1p0") &
                          (bandwidth.comparator=="composite_dob_2p5") &
                          (bandwidth.outcome=="primary_pos_rmse")]
    for scenario, group in bandwidth.groupby("scenario"):
        lines.append(f"- In {scenario}, the exploratory mean paired RMSE change for 1.0 Hz versus 2.5 Hz DOB "
                     f"with fixed GRU high-pass was {group.relative_improvement_pct.mean():+.3g}%.")
    lines += ["","## RQ6 — Same-state truth-residual headroom",""]
    for row in oracle[oracle.outcome=="primary_pos_rmse"].itertuples():
        lines.append(f"- {row.scenario}, oracle versus {row.comparator}, {row.n_pairs} completed pairs, "
                     f"{row.mean_relative_improvement_pct:+.3g}% mean paired change "
                     f"[{row.ci95_low_pct:+.3g}, {row.ci95_high_pct:+.3g}].")
    lines += ["","The diagnostic oracle uses current simulated modal state and true material parameters with the same "
              "compensation cap and bounded QP. It supplies an ideal estimator for this controller structure, "
              "not a bound on all possible control policies.","","## Scientific gates and limitations","",
              f"Failed scientific gates include {failures}." if failures!="none" else "All scientific gates passed for this profile.","",
              "The historical comparison tables keep the original stride-two data and the corrected production data "
              "separate. No cross-version significance tests are used. The L2 generating plant is a reduced-order "
              "simulation and does not independently validate physical hardware."]
    atomic(root/"Experiment_Report.md",lambda p:p.write_text("\n".join(lines)+"\n",encoding="utf-8"))
    write_json(root/"robot_parameters.json",physics_config())

