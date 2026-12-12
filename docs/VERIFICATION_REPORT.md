# Verification report — 13 December 2026

## Executed evidence

- All 18 archived simulation module/config hashes match PAPER run d9256752d7cda39bd493.
- The saved-data verifier reproduces all 600 main-trial metric rows (598 completed), all 800 archived paired rows, all outcome-specific vibration comparisons, 44 prediction summaries, 25 accepted probe ratios/RMS values and training-only normalization moments.
- All 20 final/initial GRU/MLP checkpoints load strictly into their expected architectures with finite tensor values.
- The original regression suite passes 16 tests; one dual-CUDA-device test is skipped on this CPU host.
- A new, separate SMOKE execution completes the complete pipeline, including training, validation, five-controller scenarios, diagnostics, saved-data replay and verified archive creation. Its 30 reduced-profile episodes are software verification, not new PAPER evidence.
- The pooled dynamic effect from 60 raw pairs is −6.0134676102%, with the frozen 4000-draw interval [−7.40349457,−4.82001528]%, matching the manuscript rounding.
- Publication figures and tables regenerate from the packaged inputs. Wording changes in labels do not change any numerical data.

## Documents

- The accepted-text proofreading manuscript renders in Microsoft Word as six pages.
- All 20 inline citation links follow to their intended bibliography bookmarks in native Word and were checked in its PDF export.
- All 20 original mathematical objects and all numerical table entries are retained. Table III test labels are clarified, and two figure images have regenerated terminology.
- The tracked master retains native red/blue revisions and updates the 38 comment threads; addressed threads are marked resolved where supported by the existing Word thread metadata.
- Supplement S1 has native editable equations and includes the recovered geometry, both inertia tensors, frames, full computed-wrench law/gains, initialization, trajectory generators, training/data-split details, screening, statistical definitions and file mappings.
- Original input Word and research files are unchanged. Final page images are inspected; build images and intermediate files are not publication artifacts.

## Limits and author actions

Author identity/order/affiliations and the actual AI-assisted sections/code/figures remain for author proofreading. Confirm final title/registration metadata, the primary geometry/inertia and cable-characterization source conventions, and the rationale for study-defined numerical/practical thresholds. No public repository URL, DOI or license grant has been invented.

The source-only reference check identifies the acceleration-target exceedances recorded in KNOWN_LIMITATIONS.md. Startup derivative conventions, multi-factor test shifts, unequal observer bandwidths, unresolved paired timestep sensitivity and missing modal/hardware convergence evidence are explicitly disclosed. The frozen simulator was not altered to hide these limits or improve its results.

## Data release scope

The separate asset contains exact training arrays, normalizers, ten final and ten initial checkpoints, predictions, 600 main CSV logs, validation/diagnostic CSV logs, accepted probe arrays and all original result/statistical tables. It is sufficient for the documented saved-data checks and retraining workflow. Redundant complete platform/cable state NPZ and recovery records remain in the original 4.34 GB archive, whose fingerprint and member inventory are included for a later permanent deposit.
