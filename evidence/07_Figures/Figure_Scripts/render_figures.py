"""Regenerate five publication figure groups from the manuscript bundle."""

import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
os.environ.setdefault("SOURCE_DATE_EPOCH","1794268800")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
RAW=ROOT/"03_Original_Raw_Data/data/test"
P=ROOT/"04_Processed_Results"
S=ROOT/"06_Statistics"
T=ROOT/"08_Manuscript_Tables"
OUT=ROOT/"07_Figures/Publication_Ready"
RECORDS=ROOT/"07_Figures/Processing_Records"
C=["#777777","#0072B2","#E69F00","#009E73","#D55E00"]
DOB, SPLIT="dob_qp","slow_fast_composite_qp"
SHORT=["Nominal","Slow\nuncertainty","Transition\nchirp","Fast\ndynamics","Mixed\ndisturbance"]
FULL=[s.replace("\n"," ") for s in SHORT]
METHODS=["Catenary","DOB","GRU","DOB+GRU","Split"]
COLORS={DOB:C[1],SPLIT:C[4]}
LINES={DOB:"-",SPLIT:"--"}
LABELS={DOB:"DOB-QP",SPLIT:"Split DOB+GRU"}
plt.rcParams.update({
    "font.family":"serif","font.serif":["DejaVu Serif"],
    "font.size":8,"axes.labelsize":8,"axes.linewidth":.6,"axes.spines.top":False,
    "axes.spines.right":False,"axes.axisbelow":True,"grid.alpha":.25,
    "xtick.labelsize":7.5,"ytick.labelsize":7.5,"legend.fontsize":7.4,
    "lines.linewidth":1.0,"pdf.fonttype":42,"svg.fonttype":"none","svg.hashsalt":"elcon-cp4",
    "figure.dpi":140,"savefig.dpi":600,"savefig.facecolor":"white",
})


def save(fig,name):
    OUT.mkdir(exist_ok=True,parents=True)
    for ext in ("pdf","svg","png"):
        fig.savefig(OUT/f"{name}.{ext}")
    plt.close(fig)


def panel(ax,letter):
    ax.text(0.005,.985,f"({letter})",transform=ax.transAxes,va="top",ha="left",
            fontweight="bold",bbox=dict(facecolor="white",edgecolor="none",pad=.8,alpha=.85),zorder=7)


def legend(ax,**kwargs):
    ax.legend(frameon=False,**kwargs)


def target_line(ax,x,y,method,**kwargs):
    ax.plot(x,y,color=COLORS[method],ls=LINES[method],label=LABELS[method],**kwargs)


def force_significance():
    probes=pd.read_csv(P/"validation_excitation_map.csv")
    probes=probes[probes.status=="accepted"]
    summary=pd.read_csv(T/"Experiment_A_Probe_Summary.csv")
    selection=json.loads((ROOT/"02_Models_and_Parameters/probe_selection.json").read_text(encoding="utf-8"))
    fig,axes=plt.subplots(2,1,figsize=(3.5,4.05),sharex=True,layout="constrained")
    for ax,raw,center,ylabel,letter in [
        (axes[0],"dynamic_fraction","ratio","Dynamic / total force RMS","a"),
        (axes[1],"dynamic_force_rms_N","dynamic","Dynamic force RMS (N)","b"),
    ]:
        tail="_N" if center=="dynamic" else ""
        x=summary.frequency_Hz
        y=summary[f"{center}_median{tail}"]
        ax.vlines(x,summary[f"{center}_min{tail}"],summary[f"{center}_max{tail}"],color=C[1],lw=1.25)
        ax.scatter(probes.frequency_Hz,probes[raw],s=13,color=C[1],alpha=.55,label="Accepted probe")
        ax.plot(x,y,"o-",ms=3.4,mfc="white",color="#202020",label="Median")
        ax.axvline(selection["crossover_Hz"],color=C[4],ls="--",lw=.9,label="Selected split")
        ax.set(ylabel=ylabel,xlim=(.32,4.68))
        ax.grid(axis="y")
        panel(ax,letter)
    axes[0].axhline(1,color=".55",ls=":",lw=.7)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(bottom=0)
    axes[1].set(xlabel="Injected frequency (Hz)",xticks=[.5,1.5,2.5,3.5,4.5])
    legend(axes[0],loc="upper left",bbox_to_anchor=(.035,.98))
    save(fig,"F1_Dynamic_Force_Significance")


def tracking(selection):
    data=pd.read_csv(T/"Table_III_Tracking.csv")
    fig,axes=plt.subplots(2,1,figsize=(7.16,4.25),layout="constrained")
    x=np.arange(len(SHORT))
    for i,key in enumerate(data.columns[1:]):
        axes[0].bar(x+(i-2)*.145,data[key],width=.136,color=C[i],label=METHODS[i],
                    edgecolor="#333333",linewidth=.35,hatch=["","//","..","xx","--"][i])
    axes[0].set(xticks=x,xticklabels=SHORT,ylabel="Mean primary RMSE (m)",ylim=(0,.255))
    axes[0].grid(axis="y")
    legend(axes[0],ncol=5,loc="upper center")
    panel(axes[0],"a")
    seed=selection["transition_chirp"]["seed"]
    for method in (DOB,SPLIT):
        d=pd.read_csv(RAW/f"transition_chirp/{seed}_{method}.csv.gz")
        target_line(axes[1],d.time_s,d.pos_error,method)
    axes[1].axvspan(4,8,color=".85",alpha=.35)
    axes[1].axvline(4,ls=":",lw=.75,color=".4")
    axes[1].set(xlabel="Active motion time (s)",ylabel="Position error norm (m)",xlim=(0,8),ylim=(0,None))
    axes[1].grid(axis="y")
    legend(axes[1],ncol=2,loc="upper left",bbox_to_anchor=(.045,1))
    panel(axes[1],"b")
    save(fig,"F2_Closed_Loop_Tracking")


def spectra():
    data=pd.read_csv(P/"transition_psd_by_trial.csv")
    paired=pd.read_csv(S/"paired_vibration_statistics.csv")
    paired=paired[paired.comparator==DOB].set_index("scenario").loc[
        ["nominal","slow_uncertainty","transition_chirp","fast_dynamics","mixed_disturbance"]]
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.8),layout="constrained")
    for method in (DOB,SPLIT):
        d=data[data.method==method].groupby("frequency_Hz").total_psd_m2_per_Hz.mean()
        # Limit the displayed frequency range and scale to the bins shown.
        shown=d[d.index<=12]
        target_line(axes[0],shown.index,shown.values,method)
    axes[0].axvspan(2.5,5.5,color="#E69F00",alpha=.20,label="Evaluation band")
    axes[0].set(yscale="log",xlim=(0,12),xlabel="Frequency (Hz)",ylabel="Mean summed PSD (m²/Hz)")
    axes[0].grid(axis="y")
    legend(axes[0],loc="upper right")
    panel(axes[0],"a")
    ax=axes[1]
    y=np.arange(len(FULL))
    center=paired.mean_relative_improvement_pct
    ax.errorbar(center,y,xerr=[center-paired.ci95_low_pct,paired.ci95_high_pct-center],fmt="o",
                color=C[1],capsize=2.8,markersize=3.8,lw=.9)
    ax.axvline(0,color=".3",lw=.8)
    ax.axvline(10,color=C[4],ls="--",lw=.8,label="10% study criterion")
    ax.set(yticks=y,yticklabels=FULL,xlabel="Paired band-power reduction (%)",
           xlim=(-3.3,16),ylim=(4.7,-.7))
    ax.legend(loc="lower right",frameon=True,facecolor="white",edgecolor="none",framealpha=1)
    ax.grid(axis="x")
    panel(ax,"b")
    save(fig,"F3_Band_Power_Tradeoff")


def feasibility(selection):
    d=pd.read_csv(P/"representative_stress_trace.csv")
    cfg=json.loads((ROOT/"02_Models_and_Parameters/experiment_config.json").read_text(encoding="utf-8"))
    cable=selection["boundary_constraints"]["cable_one_based"]
    fig,ax=plt.subplots(2,2,figsize=(7.16,4.35),sharex=True,layout="constrained")
    for method in (DOB,SPLIT):
        tr=d[d.method==method]
        updates=tr[tr.controller_update.astype(bool)]
        target_line(ax[0,0],tr.time_s,tr.command_N,method,drawstyle="steps-post")
        target_line(ax[0,1],tr.time_s,tr.endpoint_N,method)
        target_line(ax[1,0],updates.time_s,updates.slack,method)
        target_line(ax[1,1],updates.time_s,100*updates.active_fraction,method,drawstyle="steps-post")
    for limit in (cfg["Tmin_nominal_N"],cfg["stress_Tmax_N"]):
        ax[0,0].axhline(limit,color=".4",ls=":",lw=.75)
    ax[0,0].set(ylabel=f"Cable {cable} command (N)",ylim=(0,1010))
    ax[0,1].set(ylabel=f"Cable {cable} L2 endpoint (N)",ylim=(0,1010))
    ax[1,0].set(ylabel="Normalized allocation slack",ylim=(0,None))
    ax[1,1].set(ylabel="Cables near bound (%)",ylim=(0,106))
    for axis,letter in zip(ax.flat,"abcd"):
        panel(axis,letter)
        axis.grid(axis="y")
        axis.set_xlim(0,8)
    for axis in ax[1,:]:
        axis.set_xlabel("Active motion time (s)")
    legend(ax[0,1],loc="upper right")
    save(fig,"F4_Cable_Tension_Feasibility")


def prediction():
    d=pd.read_csv(P/"representative_ood_prediction.csv")
    pred=pd.read_csv(P/"prediction_metrics.csv")
    axis=max("xyz",key=lambda a:np.mean(d[f"target_{a}_N"]**2))
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.85),layout="constrained")
    axes[0].plot(d.time_s,d[f"target_{axis}_N"],color=C[1],label="L2 dynamic residual")
    axes[0].plot(d.time_s,d[f"gru_{axis}_N"],color=C[4],ls="--",label="GRU")
    axes[0].plot(d.time_s,d.zero_N,color=".35",ls=":",label="Zero predictor")
    axes[0].set(xlabel="Trajectory time (s)",ylabel=f"{axis.upper()} force residual (N)",xlim=(0,6))
    axes[0].grid(axis="y")
    legend(axes[0],loc="upper left",bbox_to_anchor=(.055,.99))
    panel(axes[0],"a")
    splits=["test_iid","transient","ood_freq","ood_param"]
    labels=["Parameter\nmatched","Braking","Frequency\ntest","Parameter\ntest"]
    for i,(kind,label,marker) in enumerate([
        ("zero_dynamic_residual","Zero","s"),("memoryless","MLP","^"),("global_gru","GRU","o"),
    ]):
        g=pred[pred.model==kind].groupby("split").force_vector_rmse_N.agg(["mean","min","max"]).loc[splits]
        x=np.arange(len(splits))+(i-1)*.19
        axes[1].errorbar(x,g["mean"],yerr=[g["mean"]-g["min"],g["max"]-g["mean"]],
                         fmt=marker,capsize=2.5,markersize=3.8,lw=.9,color=[C[0],C[2],C[4]][i],label=label)
    axes[1].set(yscale="log",xticks=np.arange(len(labels)),xticklabels=labels,
                ylabel="Force-vector RMSE (N)",ylim=(.8,145))
    axes[1].grid(axis="y")
    legend(axes[1],ncol=3,loc="upper center",bbox_to_anchor=(.5,.82))
    panel(axes[1],"b")
    save(fig,"F5_Temporal_Prediction_Limits")


def main():
    selection=json.loads((RECORDS/"REPRESENTATIVE_SELECTION.json").read_text(encoding="utf-8"))
    force_significance()
    tracking(selection)
    spectra()
    feasibility(selection)
    prediction()


if __name__=="__main__":
    main()

