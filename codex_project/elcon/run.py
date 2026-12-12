"""Checkpoint 2 execution entry point."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import time
import traceback
from pathlib import Path

# Set before importing numerical libraries, including in Kaggle subprocesses.
for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd
import scipy
import torch

from .config import CFG, MASTER_SEED, PROFILES, VERSION, configure
from .control import MAIN_METHODS, MAIN_SCENARIOS
from .experiments import analyze, control_trials, diagnostics, identification_data, run_probe, validation
from .export import export_evidence, result_name
from .figures import render
from .io import digest, restore_verified, verified_zip, write_csv, write_json
from .models import KINDS, load_completed_models, train_models
from .recovery import snapshot, write_inventory, writer_lock
from .replay import verify as verify_replay
from .verification import verify_physics

SOURCE = Path(__file__).resolve().parents[2]


def stage_sources(root):
    dest = root/"source"
    names = ["codex_project/elcon","docs","tests","requirements.txt","pytest.ini",
             "notebooks/ElCon_EE_2027_Checkpoint2_Master_Kaggle.ipynb",
             "ElCon_EE_2027_Checkpoint1_Frozen_Scientific_Protocol.md"]
    for name in names:
        source = SOURCE/name
        if source.is_dir():
            shutil.copytree(source,dest/name,dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        else:
            (dest/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,dest/name)


def verify_expected(root, metrics):
    required = set()
    def need(path):
        required.add(path.relative_to(root).as_posix())

    expected = {(sc, method, MASTER_SEED+700000+si*1000+j)
                for si,sc in enumerate(MAIN_SCENARIOS) for method in MAIN_METHODS
                for j in range(CFG["control_trials"])}
    actual = set(metrics[["scenario","method","trial"]].itertuples(index=False,name=None))
    if expected != actual or len(metrics) != len(expected):
        raise RuntimeError("Held-out trial accounting failed")
    if ((metrics.episode_completed==1) & (metrics.missing_steps!=0)).any():
        raise RuntimeError("Completed trial has missing samples")
    if metrics.command_bound_violation_rate.fillna(0).gt(0).any():
        raise RuntimeError("Command bound violation")
    if metrics.true_catenary_max_residual_m.fillna(0).ge(1e-5).any():
        raise RuntimeError("Catenary residual exceeded tolerance")
    for sc, method, seed in expected:
        for ext in (".npz",".csv.gz",".commit.json"):
            need(root/"data"/"test"/sc/f"{seed}_{method}{ext}")
    audit = pd.read_csv(root/"tables"/"dataset_rollout_audit.csv")
    probe = pd.read_csv(root/"tables"/"validation_excitation_map.csv")
    for row in audit[audit.status=="accepted"].itertuples():
        need(root/"data"/"identification"/row.split/f"{row.candidate_seed}.npz")
    for seed in probe.loc[probe.status=="accepted","seed"]:
        need(root/"data"/"probe"/f"{seed}.npz")
        need(root/"data"/"probe_spectra"/f"{seed}.npz")
    for seed in CFG["model_seeds"]:
        for kind in KINDS:
            need(root/"models"/f"{kind}_seed{seed}.pt")
            need(root/"models"/"initial"/f"{kind}_seed{seed}.pt")
    return required


def execute(mode, root, device_name, resume=False, max_new_pairs=None, pause_after_training=False):
    configure(mode)
    device = torch.device("cuda" if device_name=="auto" and torch.cuda.is_available() else
                          "cpu" if device_name=="auto" else device_name)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    root.mkdir(parents=True, exist_ok=True)
    sources = {p.name:digest(p) for p in sorted(Path(__file__).parent.iterdir())
               if p.suffix in {".json",".py"}}
    env = dict(python=platform.python_version(), platform=platform.platform(),
               numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
               torch=str(torch.__version__), torch_cuda=torch.version.cuda, device=str(device),
               gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if device.type=="cuda" else [],
               cpu_threads=torch.get_num_threads(), cuda_training_replicas=(
                   torch.cuda.device_count() if device.type=="cuda" and CFG["use_multi_gpu"] else int(device.type=="cuda")),
               inference_device=str(device), physics_device="cpu")
    signature = dict(mode=mode, version=VERSION, master_seed=MASTER_SEED, config=CFG,
                     software=env, sources=sources)
    signature["run_id"] = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:20]
    identity = root/"run_identity.json"
    if any(root.iterdir()):
        if not resume or not identity.exists() or json.loads(identity.read_text(encoding="utf-8")) != signature:
            raise RuntimeError("Existing output requires --resume and an identical run identity. Use a new output directory.")
    else:
        write_json(identity, signature)
    stage = "initialization"
    stage_start = time.perf_counter()
    timing_path = root/"tables"/"stage_timing.csv"
    timing = pd.read_csv(timing_path).to_dict("records") if timing_path.exists() else []
    def advance(next_stage):
        nonlocal stage, stage_start
        now = time.perf_counter()
        timing.append(dict(stage=stage, wall_seconds=now-stage_start))
        write_csv(timing_path,pd.DataFrame(timing))
        stage, stage_start = next_stage, now
        print(f"{mode} stage {stage}",flush=True)

    def pause(reason):
        frame = write_inventory(root)
        attempted = int((frame.block=="test").sum())
        write_json(root/"status.json",dict(status="paused", mode=mode, run_id=signature["run_id"],
                   attempted_main_episodes=attempted, reason=reason))
        archive = snapshot(root)
        print(f"Verified recovery snapshot: {archive}",flush=True)
        return archive

    try:
        advance("verification")
        write_json(root/"status.json", dict(status="running", mode=mode))
        write_json(root/"experiment_config.json", CFG)
        verification = verify_physics(mode)
        write_csv(root/"tables"/"verification_tests.csv",verification)
        if not verification.passed.all():
            raise RuntimeError("Physics verification failed; see verification_tests.csv")

        advance("Experiment A")
        crossover, probe = run_probe(root)
        advance("identification and training")
        training_marker = root/"training_complete.json"
        if training_marker.exists():
            infer, pred = load_completed_models(root,device)
        else:
            bundles = identification_data(root)
            infer, pred = train_models(bundles,root,device)
            del bundles
            write_json(training_marker,dict(run_id=signature["run_id"], models=2*len(CFG["model_seeds"])))
        if pause_after_training:
            return pause("training completed")
        advance("validation selection")
        dob, fixed = validation(root,crossover,infer)
        advance("Experiment B")
        metrics = control_trials(root,dob,crossover,infer,max_new_pairs=max_new_pairs)
        if metrics is None:
            return pause("matched-pair budget reached")
        required = verify_expected(root,metrics)
        gates = analyze(root,metrics,pred,probe,fixed)
        advance("diagnostics")
        diagnostics(root,infer,dob,crossover)
        render(root,probe,metrics)
        export_evidence(root,mode,metrics,pred,probe,fixed,gates,SOURCE/"docs")
        inventory = write_inventory(root)
        if len(inventory[inventory.block=="oracle_headroom"]) != 9*CFG["diagnostic_trials"]:
            raise RuntimeError("Oracle diagnostic trial inventory is incomplete")
        for record in inventory.itertuples(index=False):
            commit = root/record.record
            required.add(record.record)
            for name, sha in json.loads(commit.read_text(encoding="utf-8"))["sha256"].items():
                member = commit.parent/name
                if digest(member)!=sha:
                    raise RuntimeError(f"Episode artifact failed commit check: {member}")
                required.add(member.relative_to(root).as_posix())
        advance("saved-data replay")
        write_json(root/"replay_verification.json",verify_replay(root))
        advance("archive")
        stage_sources(root)
        filename = "ElCon_EE_2027_Final_Results.zip" if mode=="PAPER" else f"ElCon_EE_2027_{mode}_Verification.zip"
        required.update(["run_identity.json","experiment_config.json","status.json","frozen_selection.json",
            "probe_selection.json","tables/verification_tests.csv","tables/stage_timing.csv","tables/dataset_summary.csv",
            "tables/dataset_rollout_audit.csv","tables/hidden_parameter_rollout_audit.csv",
            "tables/validation_excitation_map.csv","tables/validation_excitation_map_summary.csv","tables/probe_modal_context.csv",
            "tables/training_history.csv","tables/training_summary.csv","tables/prediction_metrics.csv",
            "tables/dob_validation_tuning.csv","tables/fixed_baseline_validation_selection.csv",
            "tables/control_metrics_by_trial.csv","tables/control_completion_rates.csv","tables/acceptance_gates.csv",
            "tables/paired_control_statistics.csv","tables/paired_trial_differences.csv","tables/control_summary.csv",
            "tables/diagnostic_cutoff_ablation.csv","tables/diagnostic_cutoff_pairs.csv",
            "tables/diagnostic_coupled_sensitivity.csv","tables/diagnostic_gru_closed_loop.csv",
            "data/identification.npz","data/scalers.npz","data/predictions.npz",
            "robot_parameters.json","training_complete.json","Experiment_Report.md","replay_verification.json",
            "tables/completed_trials.csv","tables/episode_failures.csv","tables/paired_vibration_statistics.csv",
            "tables/diagnostic_oracle_by_trial.csv","tables/diagnostic_oracle_comparisons.csv",
            "manuscript/historical_tracking_comparison.csv","manuscript/historical_frequency_comparison.csv",
            "manuscript/historical_prediction_comparison.csv","manuscript/controller_outcomes.csv",
            "source/docs/Kaggle_Execution.md","source/codex_project/elcon/paper.json",
            "source/notebooks/ElCon_EE_2027_Checkpoint2_Master_Kaggle.ipynb"])
        required.update(f"figures/{figure}.{ext}" for figure in
                        ("geometry","model_hierarchy","experiment_A_force_residuals","experiment_B_tracking","training_validation")
                        for ext in ("png","pdf"))
        write_json(root/"status.json", dict(status="completed", mode=mode, run_id=signature["run_id"],
            scientific_evidence=(mode=="PAPER"), diagnostic_episodes=int(inventory.block.isin(
                ["cutoff_ablation","coupled_sensitivity","oracle_headroom"]).sum()),
            expected_episodes=len(metrics), completed_episodes=int(metrics.episode_completed.sum()),
            all_scientific_gates_passed=bool(gates.passed.all()),
            failed_scientific_gates=gates.loc[~gates.passed,"gate"].to_list()))
        archive = verified_zip(root,root.parent/filename,required,name_for=result_name)
    except Exception:
        write_inventory(root)
        write_json(root/"status.json",dict(status="failed", mode=mode, stage=stage, traceback=traceback.format_exc()))
        raise
    print(f"Verified archive: {archive} (archive build and checks: {time.perf_counter()-stage_start:.1f} s)", flush=True)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=PROFILES, default="SMOKE")
    parser.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--restore", type=Path, help="Verified snapshot attached to a fresh session")
    parser.add_argument("--max-new-pairs", type=int, help="Pause after this many new five-controller trial groups")
    parser.add_argument("--pause-after-training", action="store_true")
    parser.add_argument("--snapshot-only", action="store_true")
    args = parser.parse_args()
    if args.mode=="PAPER" and not Path("/kaggle/working").is_dir():
        parser.error("PAPER is reserved for Kaggle")
    output = args.output or ((Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd())
                             / f"elcon_cp2_{args.mode.lower()}")
    if args.max_new_pairs is not None and args.max_new_pairs < 1:
        parser.error("--max-new-pairs must be positive")
    if args.snapshot_only and args.restore:
        parser.error("Restore and snapshot are separate operations")
    output = output.resolve()
    with writer_lock(output):
        if args.snapshot_only:
            print(f"Verified recovery snapshot: {snapshot(output)}")
            return
        if args.restore:
            restore_verified(args.restore,output)
        execute(args.mode,output,args.device,args.resume or args.restore is not None,
                args.max_new_pairs,args.pause_after_training)


if __name__ == "__main__":
    main()

