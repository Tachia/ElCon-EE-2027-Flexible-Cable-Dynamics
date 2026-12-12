"""Independent numerical checks on the selected manuscript evidence."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import welch
from scipy.stats import wilcoxon

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/"04_Processed_Results"
S=ROOT/"06_Statistics"
T=ROOT/"08_Manuscript_Tables"
R=ROOT/"03_Original_Raw_Data"
DOB="dob_qp"
SPLIT="slow_fast_composite_qp"
ORDINARY=("nominal","slow_uncertainty","transition_chirp","fast_dynamics","mixed_disturbance")


def hash_file(p):
    with p.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def corrected(values):
    values=np.asarray(values)
    order=np.argsort(values)
    result=np.empty_like(values)
    result[order]=np.minimum(1,np.maximum.accumulate(values[order]*np.arange(len(values),0,-1)))
    return result


def verify_numbers():
    trials=pd.read_csv(P/"control_metrics_by_trial.csv")
    assert len(trials)==600 and trials.episode_completed.sum()==598
    assert trials.groupby(["scenario","method"]).size().eq(20).all()
    assert len(pd.read_csv(S/"paired_trial_differences.csv"))==800
    assert len(pd.read_csv(P/"prediction_metrics.csv"))==44
    gates=pd.read_csv(S/"SCIENTIFIC_GATES.csv")
    assert len(gates)==18 and (~gates.passed).sum()==7
    assert trials.command_bound_violation_rate.max()==0
    assert trials.qp_failures_episode.sum()==0

    # These formulas read original signed errors rather than the archived
    # position-error norm, summary metrics, or previous statistical functions.
    fresh=[]
    for path in sorted((R/"data/test").glob("*/*.csv.gz")):
        frame=pd.read_csv(path)
        meta=frame.iloc[0]
        if meta.scenario not in ORDINARY:
            continue
        errors=frame[["ex","ey","ez"]].to_numpy()
        square=(errors**2).sum(axis=1)
        window=(frame.time_s>=4) if meta.scenario=="transition_chirp" else np.ones(len(frame),bool)
        f, density=welch(errors,fs=100.,window="hann",nperseg=256,noverlap=128,nfft=256,
                         detrend="constant",return_onesided=True,scaling="density",axis=0,average="mean")
        keep=(f>=2.5)&(f<=5.5)
        fresh.append(dict(scenario=meta.scenario,method=meta.method,trial=meta.trial,
            primary_pos_rmse=np.sqrt(square[window].mean()),pos_rmse=np.sqrt(square.mean()),
            vibration_bandpower_m2=trapezoid(density.sum(axis=1)[keep],f[keep])))
    values=pd.DataFrame(fresh)
    assert len(values)==200
    cols=["primary_pos_rmse","pos_rmse","vibration_bandpower_m2"]
    keys=["scenario","method","trial"]
    checked=values.set_index(keys).sort_index()
    original=trials.set_index(keys).loc[checked.index,cols]
    pd.testing.assert_frame_equal(checked,original,check_dtype=False,rtol=1e-9,atol=1e-12)

    for outcome,name,seed_offset in [
        ("primary_pos_rmse","FINAL_PAIRED_RESULTS.csv",0),
        ("vibration_bandpower_m2","paired_vibration_statistics.csv",20),
    ]:
        summary=pd.read_csv(S/name)
        summary=summary[(summary.comparator==DOB)&(summary.outcome==outcome)].set_index("scenario").loc[list(ORDINARY)]
        p=[]
        for i,scenario in enumerate(ORDINARY):
            a=original.reset_index()
            pair=a[a.scenario==scenario].pivot(index="trial",columns="method",values=outcome)
            assert len(pair)==20
            d=(pair[DOB]-pair[SPLIT]).to_numpy()
            rel=100*d/pair[DOB].to_numpy()
            rng=np.random.default_rng(20261031+seed_offset+4*i+1)
            sample=rng.choice(rel,(4000,20),replace=True).mean(axis=1)
            expected=summary.loc[scenario]
            np.testing.assert_allclose([rel.mean(),*np.quantile(sample,[.025,.975])],
                [expected.mean_relative_improvement_pct,expected.ci95_low_pct,expected.ci95_high_pct],rtol=1e-9)
            p.append(wilcoxon(d,alternative="two-sided").pvalue)
        np.testing.assert_allclose(corrected(p),summary.p_two_sided_holm,rtol=1e-9)

    series=pd.read_csv(P/"accepted_probe_force_timeseries.csv.gz")
    evidence=pd.read_csv(P/"validation_excitation_map.csv").set_index("seed")
    assert series.seed.nunique()==25 and len(evidence)==27
    for seed,g in series.groupby("seed"):
        def rms(kind):
            v=g[[f"{kind}_force_{a}_N" for a in "xyz"]].to_numpy(np.float32)
            return np.sqrt(np.mean(np.linalg.norm(v,axis=1).astype(float)**2))
        dyn=rms("dynamic")
        ratio=dyn/max(rms("total"),1e-9)
        np.testing.assert_allclose([dyn,ratio],
            evidence.loc[seed,["dynamic_force_rms_N","dynamic_fraction"]].to_numpy(float),rtol=1e-7)
    for file in T.glob("Table_*.tex"):
        text=file.read_text(encoding="utf-8")
        assert text.count(r"\begin{tabular}")==text.count(r"\end{tabular}")==1
        assert r"\caption{" in text and r"\label{tab:" in text
    assert len(list(T.glob("Table_*.tex")))==7


def regenerate():
    targets=[*T.glob("Table_*.csv"),*T.glob("Table_*.tex"),*T.glob("Experiment_*.csv"),
             *(ROOT/"07_Figures/Publication_Ready").glob("F*.*")]
    assert len(targets)==31
    before={p:hash_file(p) for p in targets}
    for script in ("08_Manuscript_Tables/render_tables.py","07_Figures/Figure_Scripts/render_figures.py"):
        subprocess.run([sys.executable,str(ROOT/script)],cwd=ROOT,check=True)
    changed=[p.name for p in targets if hash_file(p)!=before[p]]
    if changed:
        raise ValueError(f"Regeneration changed verified bytes: {changed}")
    return len(targets)


if __name__=="__main__":
    verify_numbers()
    count=regenerate()
    print(f"Verified primary outcomes from 200 raw CSVs, 25 probes, paired statistics and {count} regenerated files.")

