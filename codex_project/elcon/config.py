"""Frozen PAPER settings and smaller execution-only profiles."""

import json
from pathlib import Path

MASTER_SEED = 20261031
VERSION = "FINAL-CP2-100Hz-oracle-recovery"
PAPER = json.loads(Path(__file__).with_name("paper.json").read_text(encoding="utf-8"))
CFG = PAPER.copy()

PROFILES = {
    "PAPER": {},
    "VALIDATE": dict(
        rollout_seconds=1.5, n_train_traj=2, n_val_traj=1, n_gate_val_traj=1,
        n_test_iid_traj=1, n_transient_traj=1, n_ood_freq_traj=1, n_ood_param_traj=1,
        model_seeds=[11], max_epochs=1, patience=1, batch_size=128,
        control_trials=1, validation_trials=1,
        probe_seconds=1.0, probe_seeds=1, probe_frequencies_Hz=[1, 2.5, 4],
        dob_candidates_Hz=[1, 3], diagnostic_trials=1, bootstrap_resamples=300,
    ),
    "SMOKE": dict(
        rollout_seconds=0.35, n_train_traj=2, n_val_traj=1, n_gate_val_traj=1,
        n_test_iid_traj=1, n_transient_traj=1, n_ood_freq_traj=1, n_ood_param_traj=1,
        model_seeds=[11], max_epochs=1, patience=1, batch_size=32,
        control_trials=1, control_seconds=0.36, warmup_seconds=0.04,
        validation_trials=1,
        probe_seconds=0.24, probe_seeds=1, probe_frequencies_Hz=[1, 4],
        dob_candidates_Hz=[1], diagnostic_trials=1, bootstrap_resamples=100,
    ),
}


def configure(mode):
    """Configure the process before running a single profile."""
    CFG.clear()
    CFG.update(PAPER)
    CFG.update(PROFILES[mode])
    return CFG

