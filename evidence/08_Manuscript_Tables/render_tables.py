"""Build exact CSV summaries and rounded IEEE-compatible TeX tables."""

import ast
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT/"04_Processed_Results"
M = ROOT/"02_Models_and_Parameters"
S = ROOT/"06_Statistics"
D = ROOT/"09_Diagnostics_and_Verification"
OUT = ROOT/"08_Manuscript_Tables"
NAMES = {
    "catenary_qp":"Catenary", "dob_qp":"DOB", "residual_qp":"GRU",
    "always_on_hybrid_qp":"DOB+GRU", "slow_fast_composite_qp":"Split",
}
SCENARIOS = {
    "nominal":"Nominal", "slow_uncertainty":"Slow uncertainty",
    "transition_chirp":"Transition chirp", "fast_dynamics":"Fast dynamics",
    "mixed_disturbance":"Mixed disturbance", "boundary_constraints":"Boundary stress",
}
SPLITS={"test_iid":"IID", "transient":"Transient", "ood_freq":"Frequency OOD", "ood_param":"Parameter OOD"}


def tex_escape(value):
    if pd.isna(value):
        return "--"
    text=str(value).replace("−","-").replace("–","--").replace("×","x").replace("≤","<=")
    escape={"\\":r"\textbackslash{}", "&":r"\&", "%":r"\%", "$":r"\$", "#":r"\#",
            "_":r"\_", "{":r"\{", "}":r"\}", "~":r"\textasciitilde{}", "^":r"\textasciicircum{}"}
    return "".join(escape.get(c,c) for c in text)


def tex_table(path, display, caption, label, wide=False):
    env="table*" if wide else "table"
    rows=["\\begin{"+env+"}[t]","\\centering","\\caption{"+tex_escape(caption)+"}",
          "\\label{"+label+"}","\\begin{tabular}{l"+"r"*(len(display.columns)-1)+"}",r"\hline",
          " & ".join(map(tex_escape,display.columns))+r" \\",r"\hline"]
    rows.extend(" & ".join(map(tex_escape,row))+r" \\" for row in display.itertuples(index=False,name=None))
    rows.extend([r"\hline",r"\end{tabular}","\\end{"+env+"}",""])
    path.write_text("\n".join(rows),encoding="utf-8")


def emit(name, exact, display, caption, wide=False):
    exact.to_csv(OUT/f"{name}.csv",index=False)
    tex_table(OUT/f"{name}.tex",display,caption,f"tab:{name.lower()}",wide)


def param():
    robot=json.loads((M/"robot_parameters.json").read_text(encoding="utf-8"))
    cfg=json.loads((M/"experiment_config.json").read_text(encoding="utf-8"))
    select=json.loads((M/"frozen_selection.json").read_text(encoding="utf-8"))
    rows=[]
    def row(name,value,unit,meaning,source):
        rows.append(dict(parameter=name,value=value,unit=unit,meaning=meaning,source=source))
    for name,key,unit in [
        ("Platform mass","mass_kg","kg"),("Gravity magnitude","gravity_m_s2","m/s^2"),
        ("Axial stiffness EA","cable_EA_N","N"),("Cable line density","line_density_kg_m","kg/m"),
        ("COM offset","body_com_offset_m","m"),("Inertia about O","inertia_about_O_kg_m2","kg m^2"),
        ("Inertia about COM","inertia_about_COM_kg_m2","kg m^2"),
        ("Cable pull rating","cable_pull_rating_N","N"),("Catenary endpoint tolerance","catenary_endpoint_tolerance_m","m"),
        ("QP force scale","qp_force_scale_N","N"),("QP moment scale","qp_moment_scale_Nm","N m"),
        ("QP tension scale","qp_tension_scale_N","N"),("QP solver","qp_solver","-"),
    ]:
        v=robot[key]
        row(name,json.dumps(v,separators=(",",":")) if isinstance(v,list) else v,unit,name,"robot_parameters.json/"+key)
    for i,(anchor,attachment) in enumerate(zip(robot["anchors_m"],robot["platform_attachments_m"]),1):
        row(f"Cable {i} anchor",json.dumps(anchor),"m","World anchor",f"robot_parameters.json/anchors_m[{i-1}]")
        row(f"Cable {i} attachment",json.dumps(attachment),"m","Body attachment",f"robot_parameters.json/platform_attachments_m[{i-1}]")
    for name,key,unit,meaning in [
        ("Plant step","dt","s","Rigid and modal integration"),("Controller period","controller_dt","s","QP, DOB and online inference"),
        ("Modes per cable","n_modes_ref","-","L2 state order"),("History samples","history","-","Contiguous 100 Hz samples"),
        ("History stride","history_stride","samples","Input cadence"),("Reference tension","Tref_N","N","QP reference"),
        ("Minimum command","Tmin_nominal_N","N","Box lower bound"),("Ordinary maximum command","Tmax_operating_N","N","Box upper bound"),
        ("Stress maximum command","stress_Tmax_N","N","Boundary box upper bound"),
        ("QP reference weight","qp_lambda_ref","-","Reference tension penalty"),("QP smoothing weight","qp_lambda_smooth","-","Previous tension penalty"),
        ("Residual cap","compensation_normalized_cap","-","Maximum normalized compensation norm"),
        ("Condition cutoff","control_cond_hard_limit","-","Wrench safety envelope"),("Failure penalty","failure_penalty_position_m","m","Missing-sample penalty"),
        ("Warmup","warmup_seconds","s","Before active tracking"),("Motion window","control_seconds","s","Active tracking"),
        ("Transition window starts","transition_primary_start_s","s","Primary metric starts"),
        ("Model seeds","model_seeds","-","Initialization seeds"),("Maximum epochs","max_epochs","-","Training cap"),
        ("Early stopping patience","patience","epochs","Validation-based stopping"),("Training batch size","batch_size","-","Full batch size"),
        ("Learning rate","learning_rate","-","AdamW"),("Weight decay","weight_decay","-","AdamW"),
        ("Gradient clip","grad_clip","-","Norm clipping"),("Pairs per scenario","control_trials","-","Five methods on each seed"),
        ("Bootstrap draws","bootstrap_resamples","-","Paired percentile interval"),
    ]:
        row(name,cfg[key],unit,meaning,"experiment_config.json/"+key)
    for key in ("dob_cutoff_Hz","crossover_Hz","composite_dob_cutoff_Hz"):
        row(key,select[key],"Hz","Validation selection","frozen_selection.json/"+key)
    row("Cable count",len(robot["anchors_m"]),"-","Number of independent commands","robot_parameters.json/anchors_m")
    row("Ordinary plant damping","0.008--0.022","-","Main plant uniform damping except slow uncertainty","control.py/hidden_cable_params")
    row("Slow uncertainty damping","0.008--0.020","-","Main slow-uncertainty plant damping","control.py/hidden_cable_params")
    row("IID identification damping","0.006--0.025","-","Uniform identification damping","identify.py/draw_hidden_params")
    row("Parameter OOD damping","0.002--0.005 or 0.030--0.040","-","Sampled out-of-distribution damping","identify.py/draw_hidden_params")
    tree=ast.parse((ROOT/"01_Source_Code/source/codex_project/elcon/physics.py").read_text(encoding="utf-8"))
    diameter=next(n for n in tree.body if isinstance(n,ast.Assign) and any(
        isinstance(t,ast.Name) and t.id=="CABLE_DIAMETER_M" for t in n.targets))
    row("Cable diameter",ast.literal_eval(diameter.value),"m","Nominal source metadata","physics.py/CABLE_DIAMETER_M")
    f=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="desired_wrench")
    for assign in f.body:
        if isinstance(assign,ast.Assign) and assign.targets[0].id in {"Kp","Kd","KpR","KdR"}:
            name=assign.targets[0].id
            row(name,ast.literal_eval(assign.value.args[0]),"1/s^2" if name.startswith("Kp") else "1/s",
                "Diagonal acceleration feedback gain","physics.py/desired_wrench")
    exact=pd.DataFrame(rows)
    exact.to_csv(M/"FINAL_PARAMETER_TABLE.csv",index=False)
    essential=["Platform mass","Axial stiffness EA","Cable line density","Plant step","Controller period",
               "Modes per cable","Minimum command","Ordinary maximum command","Stress maximum command",
               "Warmup","Motion window","History samples","Pairs per scenario"]
    display=exact.set_index("parameter").loc[essential,["value","unit"]].reset_index()
    display.columns=["Setting","Value","Unit"]
    tex_table(M/"FINAL_PARAMETER_TABLE.tex",display,"Essential simulation and robot parameters.","tab:parameter")
    emit("Table_I_Parameters",exact,display,"Essential simulation and robot parameters.")


def main():
    param()
    selection=json.loads((M/"frozen_selection.json").read_text(encoding="utf-8"))
    dob=selection["dob_cutoff_Hz"]
    comp=selection["composite_dob_cutoff_Hz"]
    cross=selection["crossover_Hz"]
    ctrl=pd.DataFrame([
        ("catenary_qp","L1 catenary",None,"None",None),
        ("dob_qp","L1 catenary",dob,"None",None),
        ("residual_qp","L1 catenary",None,"Full GRU",None),
        ("always_on_hybrid_qp","L1 catenary",dob,"Full GRU",None),
        ("slow_fast_composite_qp","L1 catenary",comp,"High-pass GRU",cross),
    ],columns=["method","nominal_correction","dob_Hz","learned_term","gru_highpass_Hz"])
    display=ctrl[["method","dob_Hz","learned_term","gru_highpass_Hz"]].copy()
    display.method=display.method.map(NAMES)
    display.columns=["Method","DOB (Hz)","GRU term","HP (Hz)"]
    emit("Table_II_Controllers",ctrl,display,"Controller settings with shared nominal catenary compensation and bounded allocation.")

    trials=pd.read_csv(P/"control_metrics_by_trial.csv")
    complete=trials[trials.episode_completed==1]
    primary=complete[complete.scenario!="boundary_constraints"].pivot_table(
        index="scenario",columns="method",values="primary_pos_rmse",aggfunc="mean")
    primary=primary.reindex(index=list(SCENARIOS)[:-1],columns=list(NAMES)).reset_index()
    display=primary.rename(columns=NAMES)
    display.scenario=display.scenario.map(SCENARIOS)
    for column in display.columns[1:]:
        display[column]=display[column].map(lambda n:f"{n:.4f}")
    emit("Table_III_Tracking",primary,display,"Mean primary RMSE (m), 20 completed trials per ordinary scenario. Transition uses 4--8 s.",True)
    stat=pd.read_csv(S/"FINAL_PAIRED_RESULTS.csv")
    primary=stat[(stat.comparator=="dob_qp")&(stat.outcome=="primary_pos_rmse")].copy()
    display=pd.DataFrame({"Scenario":primary.scenario.map(SCENARIOS),"Pairs":primary.n_pairs,
        "Change (%)":primary.mean_relative_improvement_pct.map(lambda n:f"{n:+.2f}"),
        "95% CI (%)":[f"[{a:+.2f}, {b:+.2f}]" for a,b in zip(primary.ci95_low_pct,primary.ci95_high_pct)],
        "Holm p":primary.p_two_sided_holm.map(lambda n:f"{n:.3g}")})
    emit("Table_IV_Paired_Tracking",primary,display,"Paired composite change versus DOB. Positive values favor the composite.",True)

    predicted=pd.read_csv(P/"prediction_metrics.csv")
    cols=["force_vector_rmse_N","moment_vector_rmse_Nm"]
    means=predicted.groupby(["split","model"])[cols].mean().unstack()
    means=means.reindex(SPLITS)
    compare=pd.DataFrame(index=means.index)
    for model,tag in [("zero_dynamic_residual","zero"),("memoryless","mlp"),("global_gru","gru")]:
        for metric in cols:
            compare[f"{tag}_{metric}"]=means[(metric,model)]
    compare["gru_force_change_pct"]=100*(1-compare.gru_force_vector_rmse_N/compare.zero_force_vector_rmse_N)
    compare=compare.reset_index()
    display=pd.DataFrame({"Split":compare.split.map(SPLITS),
        "Zero (N)":compare.zero_force_vector_rmse_N.map(lambda n:f"{n:.2f}"),
        "MLP (N)":compare.mlp_force_vector_rmse_N.map(lambda n:f"{n:.2f}"),
        "GRU (N)":compare.gru_force_vector_rmse_N.map(lambda n:f"{n:.2f}"),
        "Change (%)":compare.gru_force_change_pct.map(lambda n:f"{n:+.2f}")})
    emit("Table_V_GRU_Prediction",compare,display,"Mean force-vector RMSE over model seeds. Positive change favors GRU over zero.",True)

    stress=trials[trials.scenario=="boundary_constraints"]
    grouped=stress.groupby("method")
    out=grouped.agg(planned=("trial","size"),completed=("episode_completed","sum"),
        failure_aware_RMSE_m=("failure_aware_pos_rmse","mean"),active_fraction_mean=("active_bound_fraction","mean"),
        max_recorded_condition=("wrench_cond_max","max"),max_qp_slack_p95=("qp_slack_p95","max"),
        commanded_violations_max=("command_bound_violation_rate","max")).reindex(NAMES)
    out["terminated"]=out.planned-out.completed
    out["completed_only_RMSE_m"]=stress[stress.episode_completed==1].groupby("method").pos_rmse.mean()
    stops=pd.DataFrame(json.loads((D/"RECONSTRUCTED_TERMINATIONS.json").read_text(encoding="utf-8")))
    out["termination_reason"]=stops.set_index("method").reason
    out["rejected_condition"]=stops.set_index("method").rejected_condition
    out=out.reset_index()
    display=pd.DataFrame({"Method":out.method.map(NAMES),"Complete":[f"{n}/{N}" for n,N in zip(out.completed,out.planned)],
        "Complete RMSE":out.completed_only_RMSE_m.map(lambda n:f"{n:.3f}"),
        "Failure-aware":out.failure_aware_RMSE_m.map(lambda n:f"{n:.3f}"),
        "Active (%)":(100*out.active_fraction_mean).map(lambda n:f"{n:.1f}"),
        "Rejected cond.":out.rejected_condition.map(lambda n:f"{n:.1f}" if pd.notna(n) else "--")})
    emit("Table_VI_Boundary_Stress",out,display,"Boundary stress. RMSE in metres and condition numbers dimensionless.",True)

    gates=pd.read_csv(S/"SCIENTIFIC_GATES.csv")
    display=gates[["gate","passed"]].copy()
    display.passed=display.passed.map({True:"Pass",False:"Fail"})
    display.columns=["Criterion","Outcome"]
    emit("Table_VII_Scientific_Gates",gates,display,"Frozen scientific performance gates.",True)

    probes=pd.read_csv(P/"validation_excitation_map.csv")
    accepted=probes[probes.status=="accepted"]
    f=accepted.groupby("frequency_Hz").agg(accepted=("seed","size"),
        dynamic_median_N=("dynamic_force_rms_N","median"),dynamic_min_N=("dynamic_force_rms_N","min"),
        dynamic_max_N=("dynamic_force_rms_N","max"),ratio_median=("dynamic_fraction","median"),
        ratio_min=("dynamic_fraction","min"),ratio_max=("dynamic_fraction","max"))
    f["rejected"]=probes[probes.status!="accepted"].groupby("frequency_Hz").seed.size().reindex(f.index,fill_value=0)
    f.reset_index().to_csv(OUT/"Experiment_A_Probe_Summary.csv",index=False)

    # Preserve metric-specific windows through the original column names.
    # Completed trials supply ordinary metrics. Failure-aware metrics and attempt counts use all trials.
    numeric=list(complete.select_dtypes("number").columns.difference(
        ["trial","model_seed","episode_completed","termination_step"]))
    means=complete.groupby(["scenario","method"])[numeric].agg(["mean","std","max","min"])
    means.columns=["_".join(k) for k in means.columns]
    attempt=trials.groupby(["scenario","method"]).agg(planned=("trial","size"),completed=("episode_completed","sum"),
        failure_aware_RMSE_all_m=("failure_aware_pos_rmse","mean"),qp_attempts_all=("qp_attempts_episode","sum"),
        qp_failures_all=("qp_failures_episode","sum"))
    attempt["terminated"]=attempt.planned-attempt.completed
    attempt.join(means).reset_index().to_csv(OUT/"Experiment_B_All_Metrics.csv",index=False)


if __name__=="__main__":
    main()

