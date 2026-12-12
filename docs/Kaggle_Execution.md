# Checkpoint 2 execution guide

## Fresh Kaggle session

1. Upload `ElCon_EE_2027_Checkpoint2_Source.zip` to a private Kaggle Dataset and add it as notebook input. Import `ElCon_EE_2027_Checkpoint2_Master_Kaggle.ipynb` into a fresh notebook. The first code cell accepts the original ZIP, a uniquely identifiable renamed ZIP, or the complete extracted source folder containing `sha256.json`. It verifies each file against the manifest and checks ZIP CRC when applicable. Neither old notebooks nor old checkpoints are required.
2. Select the T4 accelerator and set `DEVICE = "cuda"` to require CUDA. The default `"auto"` also supports CPU. The supplied code supports one T4 and uses data-parallel training on two when enabled. Inference uses one device. Physics, QP and file handling run on CPU. Keep Kaggle's CUDA-enabled PyTorch. The requirements declare compatible version ranges and the run identity captures exact versions and devices.
3. Run `MODE = "SMOKE"`, then `"VALIDATE"` with the full motion horizon and reduced replication. Confirm the printed environment, completed status and archive. Set `MODE = "PAPER"` for the frozen campaign. Kaggle availability and quotas can vary. [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks).
4. Download `/kaggle/working/ElCon_EE_2027_Final_Results.zip` from the notebook output after **Verified archive**. Verification modes have their own ZIP names. A planned pause publishes a recovery ZIP.

## Time, disk and recovery

PAPER plans 600 matched controller episodes, 100 controller validation episodes, 36 cutoff-ablation episodes, 27 oracle/comparator episodes, and six integration-sensitivity episodes. Add 27 excitation probes and 118 accepted identification trajectories, plus rejected attempts and ten model fits. Roughly 0.54 million main-test plant steps and roughly 0.7 million overall are expected. The earlier local VALIDATE run completed 27,000 main-test steps in about six minutes and wrote a 361 MB archive. Extrapolating that CPU rate suggests about 2–4 hours of serial simulation, plus training and ZIP verification. This is a planning estimate. Allow roughly 5–8 GiB for the result tree and ZIP each, plus space for a recovery snapshot if kept in the same session. Kaggle documents up to 20 GB of saved output under `/kaggle/working/`. Check actual free disk and accelerator time in the active session. [Kaggle notebook technical specifications](https://www.kaggle.com/docs/notebooks).

- To split the run, set `MAX_NEW_PAIRS` to a positive budget such as 20. A chunk completes a deterministic prefix of matched five-controller groups and writes a cumulative, checksummed recovery snapshot. `PAUSE_AFTER_TRAINING = True` creates an earlier snapshot containing model and optimizer state. Each new chunk adds the next groups. The last chunk consolidates the main trials and runs diagnostics, analysis and packaging. No manual statistical pooling is needed.
- For the same live working tree, set `RESUME = True`. For a new VM, download the latest `ElCon_EE_2027_<run-directory>_Recovery.zip`, attach it as a private Dataset or saved notebook output, and set `RESTORE_ARCHIVE_NAME` to that file's exact name. Restore requires an absent output directory. Use the same source ZIP, mode, dependency versions and accelerator configuration. The restore checks hashes before publishing the tree. The runner verifies the deterministic run identity and each committed trial before reuse.
- At an interruption, optimizer and RNG state persist after each completed epoch. Raw/CSV trial pairs commit together with per-file checksums. With the notebook VM still available and the run stopped, set `SNAPSHOT_ONLY = True` to produce a new transfer ZIP. If a hard process kill leaves a sibling `elcon_cp2_<mode>.lock`, verify that the writer has exited before removing the stale lock. If the VM is gone, restore the last saved snapshot. Unsaved work after that snapshot is regenerated deterministically.
- Numerical solver failures are committed with diagnostics before the runner stops. Physical envelope terminations remain counted outcomes and missing samples receive the frozen 5 m penalty. A paused or failed tree is a recovery artifact. A verified results ZIP requires the full prescribed inventory, physics checks, saved-data replay and archive integrity checks.

## Local CPU verification

Use Python 3.11 or newer from the extracted source root. Run

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python -m codex_project.elcon.run --mode SMOKE --device cpu --output ./elcon_cp2_smoke
# Read the already verified full-horizon CPU evidence in the verification report.
```

The two reduced modes use shortened data and one model seed. Their gates are integration diagnostics. Only PAPER attempts 600 matched test episodes and uses the complete model-seed ensemble. Numerical checks and scientific performance gates have separate statuses.

## Result format

The result ZIP has the eleven numbered categories from `01_Configurations` through `11_Reproducibility`. `archive_layout.json` maps categorized names to the logical paths below. To verify and unpack a result ZIP before independent replay, use `python -m codex_project.elcon.replay <result.zip> --unpack-to <new-directory>`. The archived report answers RQ1–RQ6 and includes historical comparisons for the PAPER profile.

- `experiment_config.json`, `run_identity.json`, `probe_selection.json`, `frozen_selection.json` and `status.json` define the run and record the actual software, GPU and selected validation cutoffs.
- `data/identification.npz` contains concatenated model arrays with explicit lengths/counts by split. Individual trajectories, including raw modal and force state, are in `data/identification/<split>/<seed>.npz`. Link concatenation order to accepted rows of `dataset_rollout_audit.csv`.
- `data/probe/<seed>.npz` contains Experiment A traces. `param`, `dynamic` and `total` are signed wrench arrays about world-frame O, ordered Fx, Fy, Fz [N], Mx, My, Mz [N·m]. The frequency indicator divides dynamic force RMS by total force RMS, floored at 1e-9 N.
- Each closed-loop trial has a gzip CSV of post-integration active-step metrics and an NPZ of plant-rate records including warmup, pre-step inputs/measurements, and post-step state. NPZ `step=0` is the start of motion; CSV `step=0` is the end of that interval. Positive commanded tension is distinct from the quasi-static along-cable envelope and the L2 platform-end force magnitude. The reduced model provides no L2 interior tension field. The controller-update mask identifies 50 Hz actions and raw GRU predictions. Plant-rate held values between updates show the zero-order hold.
- `data/predictions.npz` contains signed test predictions and aligned target/sample indices. The normalizer is `data/scalers.npz`. `models/*.pt` contains CPU-portable state dictionaries. Load with `load_model` in `models.py`.
- `tables/` contains rollout attempts, completion/failure-aware metrics, paired raw differences and test results, diagnostic comparisons, and hypothesis gates. `figures/` contains PNG and PDF copies. `source/` carries the code, tests, requirements, notebooks and protocol.
- `sha256.json` records the hash of each other file in the results ZIP. The producer checks every entry against this map and tests ZIP CRCs before publishing.

## Statistical interpretation

The neutral primary family is two-sided composite-versus-DOB across the five ordinary scenarios, using paired completed-trial primary position RMSE, with Holm adjustment across five tests. The three dynamic scenarios receive emphasis. CIs are pointwise paired-bootstrap intervals. Positive differences and relative percentages favor the composite. Supplementary two-sided and historical one-sided tests adjust separately within each comparator and outcome family. The full-horizon penalized outcome includes all attempted pairs. Historical hypothesis gates use the validation-selected fixed comparator and retain the original pooled bootstrap. Stress is reported separately. Missing or undersized completed-pair tests have no unadjusted p-value and count conservatively in adjustment.

The original composite uses the selected crossover as its DOB and high-pass cutoff. The independent-seed exploratory cutoff diagnostic keeps the high-pass at 2.5 Hz and compares DOB cutoffs of 1.0 and 2.5 Hz, with both DOB-only controls. The coupled sensitivity compares base, half plant step at fixed 50 Hz control, and ten modes in noiseless transition and fast cases using the catenary controller. The separate prescribed-acceleration modal verification checks the oscillator in isolation. Timing is environment-specific and the simulator is a reduced-order generating plant. The ex-post best-fixed gap uses the best fixed controller per trial.



## Oracle and measurement interpretation

The truth oracle is an exploratory controller used only in `data/oracle_headroom`. At each candidate tension it uses the current simulated modal state and true cable parameters to evaluate L2 minus L1 on the same physical geometry and rest length. It retains the GRU-only controller's feedback, iteration limit, cap and QP bounds. It uses no future state or external-wrench label. Comparisons with GRU-only and catenary use a separate seed block and do not enter the five-controller significance family.

Inference timing reports the per-call maximum and total inference time per controller update, including conversion and synchronization in the online predictor. Cable pull rating excursions, stress/ordinary command-envelope excursions of L2 platform-end tension, and command violations are separate metrics. The QP status histogram describes successful update records, with overall solver attempts and failures counted separately, including failed updates. Prediction bias uses prediction minus truth. Temporal correlation averages within-trajectory Pearson coefficients over trajectories with nonzero variance in both signals. Magnitude capture divides predicted vector RMS by target vector RMS.

The historical relative changes versus DOB are −8.99%, −5.28% and −3.51% for transition, fast and mixed using the mean of individual paired percentages. Using the ratio of matched group means gives −7.81%, −4.60% and −3.51% respectively after rounding. Both exact values are in `Historical_Tracking_Aggregations.csv`.

## Two-T4 validation fix

Kaggle with PyTorch 2.11.0+cu130 reached GRU training and failed in validation when a DataParallel worker tried to flatten cuDNN weights made under inference mode. The corrected package uses torch.no_grad for validation. The model, loss, batching and multi-GPU selection use their existing definitions. The optional dual-GPU test checks that both devices run the validation forward pass. For an existing notebook attached to the previous source ZIP, the replacement second cell applies the same source patch after setup and uses a fresh output directory. Use the corrected ZIP for new input attachments. [PyTorch inference mode documentation](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.grad_mode.inference_mode.html) [PyTorch 2.11 parallel worker source](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/nn/parallel/parallel_apply.py#L104).
