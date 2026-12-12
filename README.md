# Flexible-cable dynamics and tension-constrained tracking

Reproducibility package for the ElCon-EE 2027 manuscript. Evidence of record: PAPER run `d9256752d7cda39bd493`, version `FINAL-CP2-100Hz-oracle-recovery`.

The result is simulation-specific: the split DOB–GRU controller has higher primary tracking RMSE than the tuned DOB in three dynamic settings, and lower target-band error power in two settings at the frozen 0.01 s plant step. Failed criteria and both early terminations are retained.

## Contents

- `codex_project/elcon/`: exact executed simulation, identification, GRU/MLP training, controller, metric and export modules; original hashes retained.
- `tests/`: original numerical/integration regression tests.
- `notebooks/`: archived master Kaggle notebook. The executed module hashes establish provenance; a separate byte-exact Kaggle editor snapshot was not available.
- `config/`: executed robot geometry, inertias, configuration, selected cutoffs and run identity.
- `evidence/`: all processed results/statistical tables, publication figures and their rendering scripts.
- `docs/`: editable supplement, source mapping, limitations, verification and release guidance.
- Separate `ElCon_EE_2027_Reproducibility_Data.zip`: training arrays, normalizers, ten final and ten initial model checkpoints, 600 main trial CSV logs, validation/diagnostic CSV logs, predictions and accepted probes. Unpack alongside the repository, producing `release-data/paper-run/`.

## Verify saved results without training

```bash
python -m venv .venv
# Activate the virtual environment using your operating system's standard command.
python -m pip install -r requirements-analysis.txt
python scripts/verify_release.py --data ../release-data/paper-run
python scripts/reproduce_figures.py --data ../release-data/paper-run
```

The first command verifies the release manifests, executed source hashes, all 600 main-history metrics, paired summaries, 44 prediction summaries and 25 probes. It uses NumPy/SciPy/pandas; no CUDA or PyTorch is needed. The figure command copies its inputs into a new output directory and regenerates labelled publication figures and tables without editing archived data.

## Retrain from the archived identification arrays

```bash
python -m pip install -r requirements.txt
python scripts/retrain.py --data ../release-data/paper-run --output ../retrained --device auto
```

Retraining uses the original frozen modules and training-only normalization. It creates a new run and never overwrites the released weights. Training takes compute time; a new software/hardware stack may produce different weights or timings. The archived results remain the comparison of record. The original PAPER data arrays contain all seven partitions, with trajectory boundaries preserved.

## Regenerate identification and run the complete simulator

Use `notebooks/ElCon_EE_2027_Reproduce_Kaggle.ipynb` with the prepared repository and data ZIPs. Its default action verifies archived results; optional actions retrain or execute SMOKE/VALIDATE/PAPER. The original Checkpoint 2 notebook is retained separately and expects its original source ZIP. PAPER execution remains deliberately restricted to Kaggle by the frozen launcher.

```bash
# Small local verification, not the full paper experiment:
python -m codex_project.elcon.run --mode SMOKE --device cpu --output ../outputs/smoke
# On Kaggle with the repository on Python's import path:
python -m codex_project.elcon.run --mode PAPER --device auto --output /kaggle/working/elcon_paper
```

Do not silently remove the Kaggle guard or mix a new execution with this archived run. The complete original archive (4,337,739,445 bytes; SHA-256 `ec9e503388799be3dd8f6725a99ac204935add062f41bdd77d35c67a3f7b93ef`) additionally contains per-step state NPZ and recovery records. Those redundant large state histories are not included in the smaller release. See `docs/DATA_SCOPE.md`.

## Public release

Public repository: https://github.com/Tachia/ElCon-EE-2027-Flexible-Cable-Dynamics

Versioned reproducibility release: https://github.com/Tachia/ElCon-EE-2027-Flexible-Cable-Dynamics/releases/tag/v1.0.0-review

Download the separate [reproducibility data ZIP](https://github.com/Tachia/ElCon-EE-2027-Flexible-Cable-Dynamics/releases/download/v1.0.0-review/ElCon_EE_2027_Reproducibility_Data.zip). Its SHA-256 is `d304366a826bf8c9cd2740ba5fc5617d0aa84289d58a662fee1bba7bdb8ca41c`.

Read [Supplement S1 (PDF)](docs/ElCon_EE_2027_Supplement_S1.pdf) or download its editable Word copy from `docs/`.

This review release preserves the archived experiment and its limitations. Approved author metadata, license terms and manuscript-specific AI disclosures remain pending author proofreading. No software or data license grant is implied; see `LICENSE_STATUS.md`. This release is not a claim of conference acceptance or final manuscript approval. GitHub tags are version identifiers, not a DOI or an immutable preservation service.
