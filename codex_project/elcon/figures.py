"""Title-free manuscript figures with explicit units."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .control import MAIN_METHODS, MAIN_SCENARIOS
from .physics import ANCHORS, cable_geometry


def save(fig, root, name):
    folder = root/"figures"
    folder.mkdir(exist_ok=True)
    for suffix in ("png","pdf"):
        fig.savefig(folder/f"{name}.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def render(root, probe, metrics):
    fig, ax = plt.subplots(subplot_kw=dict(projection="3d"),figsize=(6,4))
    B = cable_geometry(np.array([0.,0.,2.]),np.eye(3))["B"]
    ax.scatter(*ANCHORS.T,label="Anchors")
    ax.scatter(*B.T,label="Attachments")
    for a,b in zip(ANCHORS,B):
        ax.plot(*np.stack([a,b]).T,color=".4",lw=.8)
    ax.set(xlabel="x [m]",ylabel="y [m]",zlabel="z [m]")
    ax.legend()
    save(fig,root,"geometry")

    fig, ax = plt.subplots(figsize=(8,2))
    ax.set_axis_off()
    for x, label in zip([.14,.50,.86],["L0\nStraight massless","L1\nElastic catenary","L2\nCatenary + transverse modes"]):
        ax.text(x,.55,label,ha="center",va="center",bbox=dict(boxstyle="round",fc="white"))
    for a,b in [(.26,.38),(.63,.72)]:
        ax.annotate("",(b,.55),(a,.55),arrowprops=dict(arrowstyle="->"))
    ax.text(.5,.14,r"$\Delta h_{\rm tot}=\Delta h_{\rm par}+\Delta h_{\rm dyn}$",ha="center")
    save(fig,root,"model_hierarchy")

    fig, (a,b) = plt.subplots(2,1,sharex=True,figsize=(6,6))
    f = probe.frequency_Hz
    a.plot(f,probe.dynamic_fraction_median,"o-")
    a.axhline(.5,color=".5",ls=":")
    a.set(ylabel=r"Median $\rho_{\mathrm{dyn}}$ [1]")
    for col, label in [("dynamic","Dynamic"),("parameter","Parameter"),("total","Total")]:
        b.plot(f,probe[f"{col}_force_rms_N_median"],"o-",label=label)
    b.axhline(5,color=".5",ls=":")
    b.set(xlabel="Injected micro-excitation frequency [Hz]",ylabel="Median force RMS [N]")
    b.legend()
    for ax in (a,b):
        ax.grid(alpha=.25)
    save(fig,root,"experiment_A_force_residuals")

    fig, (a,b) = plt.subplots(2,1,sharex=True,figsize=(10,7))
    positions = np.arange(len(MAIN_SCENARIOS))
    for i, method in enumerate(MAIN_METHODS):
        g = metrics[metrics.method==method]
        completed = g[g.episode_completed==1]
        track = completed.groupby("scenario").primary_pos_rmse.mean().reindex(MAIN_SCENARIOS)
        robust = g.groupby("scenario").failure_aware_pos_rmse.mean().reindex(MAIN_SCENARIOS)
        x = positions+(i-2)*.15
        a.bar(x,track,.14,label=method)
        b.bar(x,robust,.14)
    a.set_ylabel("Mean completed-trial primary RMSE [m]")
    b.set_ylabel("Mean failure-aware full RMSE [m]")
    b.set_xticks(positions,[s.replace("_"," ") for s in MAIN_SCENARIOS],rotation=20)
    a.legend(fontsize=8,ncol=2)
    save(fig,root,"experiment_B_tracking")

    hist = pd.read_csv(root/"tables"/"training_history.csv")
    fig, ax = plt.subplots(figsize=(6,4))
    for (kind,seed), group in hist.groupby(["model","seed"]):
        ax.plot(group.epoch+1,group.val_loss,label=f"{kind} {seed}")
    ax.set(xlabel="Epoch",ylabel="Validation loss [1]",yscale="log")
    ax.legend(fontsize=7)
    save(fig,root,"training_validation")

