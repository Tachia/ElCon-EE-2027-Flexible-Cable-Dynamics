# Checkpoint 2 audit and implementation plan

The frozen Checkpoint 1 protocol governs this implementation. The seven historical notebooks and six result/data files remain in their original locations. All notebook code cells parsed. All five ZIPs passed CRC verification. The two V3 ZIPs are byte-identical. The standalone precursor CSV gzip carries the same data payload as the precursor ZIP member, subject to checksum verification. None of the result ZIPs ships its source notebook or Python code.

| Source | Implemented comparison and numerical lineage |
|---|---|
| Precursor | Straight vs. extensible catenary. Direct and residual MLPs learn wrench corrections from offline data. No stateful L2 benchmark. |
| V2 | L0/L1/L2 and memoryless/global/structured temporal residuals. Early catenary path and different control evaluation. |
| V2.1 | Stability-corrected rollouts and reference policy, with the older catenary solver. Additional notebook present locally. |
| V2.2 | Continuation and transformed least-squares rescue for valid sagging configurations. Basis of the final L1 solver. |
| V2.3 | Adds tension-servo realization and failure-aware summaries. The final benchmark supersedes its actuator realization. |
| V3 | Shared local encoder and cross-cable attention, adaptive gate and braking emphasis. Archived gates show failed materiality, gate separation, dynamic wins, slack and latency. |
| FINAL | Frozen L2 plant, feedback excitation map, dynamic-only prediction, five matched controllers, validation-only selection, and retained negative tracking findings. |

| Requirement | Existing evidence | Checkpoint 2 disposition |
|---|---|---|
| Geometry, reference O and allocation | FINAL world wrench map, COM parallel-axis conversion and box least-squares QP | Preserve weights, geometry, signs and solver. Verify Jacobian by finite differences, Newton–Euler round-trip, QP optimality and bounds. |
| Catenary and modal dynamics | FINAL continuation/rescue, exact forced oscillator under local constant forcing and midpoint rigid update | Preserve operating-envelope equations. Tighten verification to 10 micrometres. Explicitly reject unsupported vertical slack configurations and preserve diagnostics. |
| Experiment A | Nine frequencies, three deterministic seeds, validation-only selection | Preserve identification feedback at 100 Hz. Export every accepted trace and rejected seed, modal frequencies, force spectra and condition/allocation diagnostics. |
| Prediction and data isolation | Dynamic-only targets and train-only scaling. FINAL actually subsamples sequence inputs at 50 Hz | Correct input history to contiguous 100 Hz with 50 Hz prediction cadence. Archived models retain the old input semantics and are checked separately. |
| Controller matching | FINAL QP iteration counts and DOB/GRU filters. Extra DOB noise draws make mixed measurement realizations method-dependent | Preserve control equations, iteration counts and historical cutoff coupling. Apply a common measurement noise schedule. Export full held inputs, filter outputs and measured/true state. |
| Raw outputs and metrics | FINAL logs lack modal vectors, signed predictions, warmup and probe traces. Historical terminal sentinel counts as a sample in penalized RMSE | Export those fields and correct missing-step accounting. Keep completed-only primary outcome and paired penalized outcomes. Update trapezoidal integration API without changing the Welch rule. |
| Paired inference and gates | FINAL one-sided Wilcoxon, comparator-wise Holm, paired bootstrap and fixed baseline | Preserve those, add two-sided signed tests and adjusted p-values, include raw paired differences and an all-trials failure-aware analysis. Never halt on hypothesis failure. |
| Diagnostics and integrity | Historical artifacts, limited oscillator verification and no packaged code | Recompute archived metrics from logs, reload legacy weights and scalers, add independent-seed cutoff ablations and coupled sensitivity, and validate ZIP contents and SHA-256. |

Implementation order

1. Port the final numerical kernels and experiment definitions to importable modules with frozen configuration and explicit source lineage.
2. Implement audited causal data, validation selection, training and resumable matched evaluation with per-trial raw files.
3. Add statistics, figures, diagnostic runs and archive validation. Use separate output profiles for reduced runs and PAPER.
4. Run automated CPU tests, historical offline verification and the reduced end-to-end workflow. Package the notebook and source for Kaggle.

The final plant uses an algebraic tension-to-rest-length mapping each plant step. Its parameter table inherited a V2.3 actuator-lag row that the final plant does not execute. The final model is reduced-order and simulation-only. Archived negative gates remain historical results, including frequency-OOD prediction, slack, pooled and scenario tracking, and the aggregate vibration gate.

## Historical execution differences

- The precursor used 160/30/30 trajectory splits in PAPER. It compared direct, residual and physics-guided residual MLPs, with a catenary oracle in its own closed-loop benchmark.
- V2 used 15-second identification rollouts and 48/10 training/validation trajectories. V2.1 shortened rollouts to 6 seconds and increased those counts to 64/12. V2 through V2.3 used 50-step windows and up to 90 epochs at batch size 384 with patience 12. They compared six controllers, including rigid and structured learned baselines, in eight scenarios with braking, payload, parameter OOD, disturbance and actuator cases.
- V3 adopted a 50 Hz controller with stride-two history, validation/gate-validation partitions of 10/6, and 80 epochs at batch size 512 with patience 10. Its shared cable GRU plus attention predicted local dynamic force, with a wrench-consistency loss. The gate calibrated residual magnitude on validation. The archived comparison included rigid, catenary, DOB, global GRU and gated coupled GRU, plus an always-on gate diagnostic. Its controller and data differ from FINAL.
- FINAL increased validation to 12 trajectories, retained six gate-validation trajectories as a separate data partition, and dropped the trained coupled model and adaptive gate. It tuned DOB and selected a fixed comparator from disjoint closed-loop validation blocks. It used 4,000 bootstrap resamples and the dynamic-cases emphasis from Checkpoint 1. No V2, V2.1 or V2.2 results ZIP is present in the workspace.

The V2.3 archive records full structured-controller completion, failure of the ordinary normalized-slack gate, and only 2 of 4 required tracking challenge wins. The V3 archive records 100/100 proposed completions alongside failed coupled-prediction, gate-separation, ordinary-slack, latency and transient tracking gates. The precursor's large reported improvements used its different catenary model, scenarios and three paired comparisons per condition. Those effects are kept in the precursor archive and are outside the FINAL comparison.
