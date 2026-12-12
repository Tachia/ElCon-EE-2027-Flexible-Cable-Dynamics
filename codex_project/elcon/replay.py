"""Recompute trial metrics and paired inference from a completed CP2 output tree."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CFG, configure
from .experiments import read_episode
from .io import restore_verified
from .metrics import metric_rows, paired_statistics, summarize_control, vector_rms


def verify(root):
    identity = json.loads((root/"run_identity.json").read_text(encoding="utf-8"))
    configure(identity["mode"])
    if identity["config"] != CFG:
        raise ValueError("Archived config does not match this source version")
    keys = ["scenario","method","trial"]
    logs = sorted((root/"data"/"test").glob("*/*.csv.gz"))
    metric = pd.DataFrame([summarize_control(read_episode(path)) for path in logs])
    expected = pd.read_csv(root/"tables"/"control_metrics_by_trial.csv",keep_default_na=False)
    for col in metric.columns:
        if col != "termination_reason":
            expected[col] = expected[col].replace("",np.nan)
    regenerated = metric.set_index(keys).sort_index()
    expected = expected.set_index(keys).sort_index()[regenerated.columns]
    numeric = regenerated.columns.difference(["termination_reason"])
    expected[numeric] = expected[numeric].apply(pd.to_numeric)
    pd.testing.assert_frame_equal(regenerated,expected,check_dtype=False,atol=1e-12,rtol=1e-9)
    stat, pairs = paired_statistics(metric)
    for result, name in [(stat,"paired_control_statistics"),(pairs,"paired_trial_differences")]:
        archived = pd.read_csv(root/"tables"/f"{name}.csv")
        pd.testing.assert_frame_equal(result,archived,check_dtype=False,atol=1e-11,rtol=1e-9)
    prediction = pd.read_csv(root/"tables"/"prediction_metrics.csv")
    probe = pd.read_csv(root/"tables"/"validation_excitation_map.csv")
    with np.load(root/"data"/"predictions.npz",allow_pickle=False) as data:
        for row in prediction.itertuples(index=False):
            target = data[f"{row.split}_target"]
            predicted = (np.zeros_like(target) if row.seed == -1 else
                         data[f"{row.split}_{row.model}_{row.seed}"])
            actual = metric_rows(target,predicted,row.model,row.split,row.seed,data[f"{row.split}_trajectory_index"])
            for field,value in actual.items():
                if field not in {"model","split","seed"}:
                    np.testing.assert_allclose(value,getattr(row,field),rtol=1e-9,atol=1e-11)
    accepted = probe[probe.status=="accepted"]
    for row in accepted.itertuples(index=False):
        with np.load(root/"data"/"probe"/f"{row.seed}.npz",allow_pickle=False) as data:
            for kind in ("param","dynamic","total"):
                for interval, label in [(slice(0,3),"force_rms_N"), (slice(3,6),"moment_rms_Nm")]:
                    np.testing.assert_allclose(vector_rms(data[kind][:,interval]),
                                               getattr(row,f"{kind}_{label}"),rtol=1e-9)
            ratio = vector_rms(data["dynamic"][:,:3])/max(vector_rms(data["total"][:,:3]),CFG["probe_ratio_epsilon_N"])
            np.testing.assert_allclose(ratio,row.dynamic_fraction,rtol=1e-9)
    evidence = dict(trial_metrics=len(metric), paired_rows=len(pairs),
                    prediction_rows=len(prediction), accepted_probes=len(accepted))
    print(f"Verified saved-data replay: {evidence}",flush=True)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--unpack-to",type=Path,help="New directory for a categorized results ZIP")
    args = parser.parse_args()
    root = restore_verified(args.root,args.unpack_to,categorized=True) if args.unpack_to else args.root
    verify(root)

