# Checkpoint 2 verification

## Local CPU

- **13 automated tests passed** on Python 3.14. NumPy 2.4.4, SciPy 1.17.1, pandas 3.0.3 and PyTorch 2.12.0 were used for local checks. The tests cover the wrench/length Jacobian, COM dynamics, the catenary and its sagging and vertical limits, the QP KKT conditions, causal sample windows, train-only scaling, seed separation, dynamic label decomposition, matched measurement noise, replay of online input windows, transition timing, Welch band power, failure penalties, paired statistics, epoch continuation and ZIP integrity.
- **SMOKE completed 30 of 30 episodes** across all five controllers and six conditions. It produced both reduced trained models, both experiments, the cutoff and coupled-plant diagnostics, and a CRC- and SHA-256-validated ZIP. An additional run using the same output tree and `--resume` completed. Independent replay rebuilt all 30 trial rows and 36 paired rows from the exported gzip CSVs.
- The standalone verification exercised 64 catenary stress cases in SMOKE, with zero failures and a maximum endpoint residual of 3.39e-12 m. The fixed-geometry modal checks measured 4.97% relative wrench RMS difference under step halving and 0.63% when adding two modes to the fine-step reference.
- The master notebook's code cells passed syntax parsing. The full PAPER run and CUDA/T4 path require the Kaggle environment.

## Archived FINAL replay

- Recomputed seven logged metrics for each of 600 archived episodes, including primary/full-horizon RMSE, Welch band power and failure-aware RMSE. The maximum absolute difference from the saved per-trial values was about 1.1e-16. Rebuilt the original one-sided paired statistics, bootstrap intervals and Holm corrections.
- Reloaded ten archived model state dictionaries and checked the saved normalizers against the archived training data. Recomputed 44 prediction evaluations with archived input spacing. The largest absolute force/moment RMSE difference was 3.8e-6 in the respective units.
- All 18 performance and safety gate statuses match the historical archive. A separate finite-array check agreed with the seven historical dataset-integrity gates. The Experiment A historical gate replay uses its exported frequency summary.
- The historical pooled tracking result is a mean paired change of −5.93% with a 95% interval of [−7.03%, −4.88%] versus the validation-selected DOB. The historical prediction, ordinary-slack, tracking, and aggregate vibration gates stay failed. These are historical outcomes with the archived sequence timing and noise realization.

To replay a completed CP2 directory, run `python -m codex_project.elcon.replay <result-directory>` from its source checkout. To repeat the historical audit, run `python -m codex_project.elcon.historical --archives previous_results --output <audit-directory>` with the original archives accessible.


## Full-horizon CPU preflight

VALIDATE completed all 30 tracking episodes with the 8 s motion horizon and 1 s warmup, all 12 cutoff-ablation episodes and all six coupled-sensitivity episodes. Replay independently rebuilt 30 trial metrics and 40 paired rows. Each transition episode contributed 401 primary samples. The 320-case catenary stress check passed with a maximum residual of 3.39e-12 m. The result ZIP passed entry and SHA-256 checks.

| Scenario | Half-step primary RMSE change | Half-step 2.5–5.5 Hz error-power change | Ten-mode error-power change |
|---|---:|---:|---:|
| transition_chirp | -0.60% | -23.55% | +0.06% |
| fast_dynamics | +0.69% | -19.09% | +0.03% |

These are two catenary-baseline runs per numerical setting. The tracking RMSE was comparatively stable, while the band-power outcome was materially sensitive to the plant step. The frozen 100 Hz setting remains in PAPER. Interpretation of relative vibration benefits requires care because this sensitivity check leaves the effect on controller differences unresolved. The raw sensitivity summary is in `VALIDATE_Coupled_Sensitivity.csv`.

Local VALIDATE ZIP SHA-256 `5221ebfda5fe930e7b029d2faa4807884070dc732ff98311a4c6d4def2a3aa29` (361,324,911 bytes).

The master notebook bootstrap extracted and verified the source ZIP in a local path-substitution test. The project directory was delivered without existing Git metadata. The separate source Git bundle provides a release commit and the `checkpoint-2` tag.
