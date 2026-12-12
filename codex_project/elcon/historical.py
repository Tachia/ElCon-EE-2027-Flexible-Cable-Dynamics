"""Offline archive audit. Keeps the archived model's 50 Hz input stride."""

import argparse
import gzip
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import CFG, configure
from .io import digest, write_csv, write_json
from .metrics import metric_rows, paired_statistics, scientific_gates, summarize_control
from .models import EVAL_SPLITS, KINDS, SequenceDataset, fit_scalers, load_model, predict_dataset


def member(z, name):
    names = [p for p in z.namelist() if p.endswith("/"+name)]
    if len(names) != 1:
        raise ValueError(f"Expected one {name}: {names}")
    return z.read(names[0])


def audit(archives, out):
    configure("PAPER")
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for path in sorted(archives.glob("*.zip")):
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
            if bad:
                raise RuntimeError(f"{path}: {bad}")
            manifest.append(dict(file=path.name, sha256=digest(path), entries=len(z.namelist()),
                                 checkpoints=sum(n.endswith(".pt") for n in z.namelist()), crc_ok=True))
    data = archives/"cdpr_residual_dataset.csv.gz"
    standalone = digest(data)
    with zipfile.ZipFile(archives/"cdpr_residual_wrench_results.zip") as z:
        identical = z.read(next(n for n in z.namelist() if n.endswith("/"+data.name))) == data.read_bytes()
    with gzip.open(data,"rt") as f:
        columns = f.readline().strip().split(",")
    write_json(out/"Historical_Archive_Inventory.json",dict(archives=manifest,
        standalone=dict(name=data.name,sha256=standalone,identical_to_precursor_zip_member=identical,columns=columns)))

    with zipfile.ZipFile(archives/"cdpr_slow_fast_composite_final_results.zip") as z:
        def table(name):
            return pd.read_csv(io.BytesIO(member(z,f"tables/{name}.csv")))
        logs = pd.read_csv(io.BytesIO(member(z,"data/closed_loop_logs.csv.gz")),compression="gzip",low_memory=False)
        metric = pd.DataFrame([summarize_control(g) for _,g in logs.groupby(["scenario","method","trial"],sort=False)])
        del logs
        keys = ["scenario","method","trial"]
        original = table("control_metrics_by_trial").set_index(keys).sort_index()
        regenerated = metric.set_index(keys).sort_index()
        compared = ["primary_pos_rmse","pos_rmse","vibration_bandpower_m2","failure_aware_pos_rmse",
                    "episode_completed","actual_tension_max","qp_slack_p95"]
        pd.testing.assert_frame_equal(original[compared],regenerated[compared],check_dtype=False,atol=1e-12,rtol=1e-8)
        stats, pairs = paired_statistics(metric)
        original_stats = table("paired_control_statistics").set_index(["scenario","comparator"]).sort_index()
        recomputed_stats = stats[stats.outcome=="primary_pos_rmse"].set_index(["scenario","comparator"]).sort_index()
        cols = ["mean_relative_improvement_pct","ci95_low_pct","ci95_high_pct","p_raw","p_holm"]
        pd.testing.assert_frame_equal(original_stats[cols],recomputed_stats[cols],check_dtype=False,atol=1e-12,rtol=1e-8)
        write_csv(out/"Historical_Paired_Statistics_Recomputed.csv",stats)
        with np.load(io.BytesIO(member(z,"data/scalers_v3.npz")),allow_pickle=False) as f:
            scalers = dict(f)
        packed = np.load(io.BytesIO(member(z,"data/identification_dataset_v3.npz")),allow_pickle=False)
        train = {k:packed[f"train_{k}"] for k in ("features","ylocal","ywrench")}
        for k,v in fit_scalers(train).items():
            np.testing.assert_allclose(v,scalers[k],rtol=1e-10,atol=1e-12)
        trained = {(kind,seed):load_model(kind,io.BytesIO(member(z,f"models/{kind}_seed{seed}.pt")))
                   for kind in KINDS for seed in CFG["model_seeds"]}
        counts = dict(test_iid=12,transient=8,ood_freq=8,ood_param=8)
        rows = []
        for split in EVAL_SPLITS:
            bundle = {k:packed[f"{split}_{k}"] for k in ("features","ywrench")}
            bundle.update(traj_len=600,n_traj=counts[split])
            ds = SequenceDataset(bundle,scalers,25,2,2)
            target = bundle["ywrench"][ds.indices]
            rows.append(metric_rows(target,np.zeros_like(target),"zero_dynamic_residual",split,-1))
            for (kind,seed),model in trained.items():
                pred = predict_dataset(model,ds,scalers,torch.device("cpu"))
                rows.append(metric_rows(target,pred,kind,split,seed))
        packed.close()
        pred = pd.DataFrame(rows)
        write_csv(out/"Historical_Prediction_Recomputed.csv",pred)
        pred_fields = ["force_vector_rmse_N","moment_vector_rmse_Nm"]
        pred_index = ["model","split","seed"]
        old_prediction = table("prediction_metrics").set_index(pred_index).sort_index()
        new_prediction = pred.set_index(pred_index).sort_index()
        pd.testing.assert_frame_equal(old_prediction[pred_fields],new_prediction[pred_fields],
                                      check_dtype=False,atol=2e-4,rtol=1e-5)
        fixed = json.loads(member(z,"run_manifest.json"))["best_fixed_method"]
        gates = scientific_gates(metric,pred,table("validation_excitation_map_summary"),stats,pairs,fixed)
        archived = table("acceptance_gates")
        observed = gates.set_index("gate").passed
        pd.testing.assert_series_equal(archived.set_index("gate").loc[observed.index,"passed"],observed)
        write_csv(out/"Historical_Gates_Recomputed.csv",gates)
        write_json(out/"Historical_Verification.json",dict(
            source="FINAL-slow-fast-composite-2026-10-31", episodes=len(metric), compared_fields=compared,
            model_checkpoints=len(trained), model_predictions=len(pred), historical_history_stride=2,
            archived_paired_statistics_match=True, historical_gates_match=len(gates),
            original_best_fixed_method=fixed,
            max_absolute_metric_difference=float((original[compared]-regenerated[compared]).abs().max().max()),
            max_absolute_prediction_metric_difference=float(
                (old_prediction[pred_fields]-new_prediction[pred_fields]).abs().max().max())))
    print("Historical logs, statistics, checkpoints, normalizers and gates verified.",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives",type=Path,default=Path("previous_results"))
    parser.add_argument("--output",type=Path,default=Path("docs"))
    args = parser.parse_args()
    audit(args.archives,args.output)


if __name__ == "__main__":
    main()

