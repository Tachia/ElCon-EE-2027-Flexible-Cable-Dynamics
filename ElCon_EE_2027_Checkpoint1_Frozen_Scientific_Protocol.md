# ElCon-EE 2027: Checkpoint 1, Scientific Design and Notebook Audit

**Status:** scientific specification for Codex handoff, 9 November 2026. **No new Kaggle simulation was executed during this audit.** The uploaded notebooks were parsed and Python syntax checked. Earlier exported results were inspected where available. Numbers from historical runs are not newly reproduced.

## 1. Scientific identity and scope

**Paper title:** Flexible-Cable Dynamics and Constrained Tracking in an Eight-Cable Parallel Robot: A Comparative Study of Disturbance-Observer and Temporal Compensation.

**Question:** Under a controlled operating envelope, when is the stateful cable-dynamic contribution significant, and does temporal compensation add tracking benefit beyond a validation-selected disturbance observer under common tension constraints?

**Claims permitted by current evidence:** A simulation-only comparative benchmark; a frequency-dependent model-residual assessment; a negative/conditional finding on the added value of GRU temporal compensation; a localized frequency-band benefit in one scenario. **Not permitted:** physical validation, a finite-element truth model, categorical controller superiority, or asserting all proposed performance acceptance gates passed.

**Version hierarchy:** early physics-guided residual-wrench MLP -> V2 -> V2.2 (robust catenary solver) -> V2.3 (stable/failure-aware benchmark) -> V3 (coupled adaptive temporal residual) -> final slow-fast composite (the definitive benchmark). Preserve original versions as provenance, not interchangeable data sources.

## 2. Source notebooks and reproducibility

- `CDPR_Physics_Guided_Residual_Wrench_Kaggle_Master(1).ipynb`: precursor rigid versus elastic-catenary residual-wrench learning; not the definitive flexible-dynamics controller benchmark.
- `CDPR_Temporal_Residual_Master_Experiment_V2_FINAL_Kaggle(1).ipynb`: L0/L1/L2 hierarchy and history-based residual learning.
- `CDPR_Temporal_Residual_Master_Experiment_V2_2_FINAL_Kaggle(2).ipynb`: strengthened elastic-catenary solve.
- `CDPR_Temporal_Residual_Master_Experiment_V2_3_FINAL_Kaggle(1).ipynb`: updated actuator/constraint stress and failure-aware assessment.
- `CDPR_Adaptive_Temporal_Residual_Master_Experiment_V3_FINAL_Kaggle(1).ipynb`: coupled temporal estimator and adaptive-gate experiments; no validated superiority.
- `CDPR_SlowFast_Composite_Final_Study_Kaggle(1).ipynb`: authoritative final experiment design and results, frozen run version `FINAL-slow-fast-composite-2026-10-31`.

All six uploaded notebooks have valid JSON and their code cells parse as Python. This is a **static syntax check only**, not proof that their execution will succeed on a new Kaggle session. Verify package/API compatibility, full runs and checksum-backed outputs in the later implementation stage.

## 3. Frozen physical benchmark from the FINAL notebook

- Eight-cable, six-DOF suspended platform; nominal geometry anchors at corners of a 15 x 11 x 6 m support, with two coincident nominal anchors at each of four pillar locations; eight distinct platform attachments from the uploaded final notebook.
- Nominal mass 79 kg; inertia tensor and center-of-mass first moments defined about the published platform reference O and converted to COM inertia. Loaded alternative mass 200 kg is provenance, **not automatically active in every test**.
- Cable nominal diameter 4 mm; nominal mass per length 0.0685 kg/m; *linearized* low-force effective EA = 339 kN. Published ISO two-point 860 kN is recorded but not the effective linear stiffness used.
- Ordinary commanded tensions [150,1500] N, commanded nominal 400 N, separate stress-test upper bound 900 N, published winch pull capability 4150 N. Clearly distinguish commanded and **actual** elastic cable tensions.
- Integration step `dt=0.01 s` (100 Hz); control update every two steps (50 Hz); 8 retained modal harmonics per cable in PAPER mode, with transverse 3D vectors projected orthogonal to cable direction; modal excitation integrated by exact damped-oscillator step under locally piecewise-constant forcing. The entire coupled model is still an **approximation**, not a rigorous spatial FEM.
- The study uses Python/NumPy/SciPy for catenary force solve, dynamics and bounded allocation, PyTorch CUDA for GRU learning. Kaggle target GPU T4 x2, CPU for many solver/control kernels. Do not describe it as a MuJoCo experiment.

### Mathematical requirements

Define world anchors `a_i`, platform origin `p`, rotation `R`, body offsets `b_i`, world attachments `r_i=Rb_i`, cable vector `ell_i=a_i-p-r_i`, length `L_i=||ell_i||`, direction `u_i=ell_i/L_i`, and cable wrench column `[u_i; r_i cross u_i]`. Stack columns into `W` (6x8), hence `Ldot=-W^T [v;omega]`. If using a length Jacobian `J_length`, then `W=-J_length^T`; never conflate the positive wrench matrix with the derivative-of-length Jacobian. Rigid Newton-Euler dynamics use the COM offset and a consistent world-frame inertia/gravity convention.

**L0:** straight, massless kinematic cable reference. **L1:** numerical extensible elastic catenary including gravity, mass per length, compatible cable rest length and endpoint geometry, with robust solver residual checks. **L2:** L1 with history-dependent transverse modal displacement `q_im`, velocities `qdot_im`, approximate frequency `omega_im = (m*pi/L_i) sqrt(T_i/mu_i)`, damped oscillator driven by transverse platform acceleration, geometric-stretch tension contribution and altered end-force direction. The actual final notebook's equations, damping, signs, and numerical updates are authoritative for reproduction, not generic replacements.

Define nominal catenary wrench `h_L1,nom`, true-parameter quasi-static wrench `h_L1,true`, and dynamic wrench `h_L2,true`. Use *consistent* component definitions:

- `Delta h_par = h_L1,true - h_L1,nom`.
- `Delta h_dyn = h_L2,true - h_L1,true`.
- `Delta h_tot = Delta h_par + Delta h_dyn = h_L2,true - h_L1,nom`.
- Study's published frequency indicator: `rho_dyn(f) = RMS(||Delta F_dyn||) / max(RMS(||Delta F_tot||), epsilon)` on the force components only, with RMS explicitly calculated as `sqrt(mean(sum_j F_j(t)^2))`. This is **a ratio of norms**, not a strict fraction of a positive additive energy partition. It can exceed 1 when contributions cancel; report the near-zero denominator handling and accepted-run counts.

**Caveat:** This L2 simulator is simultaneously the generating plant and the source of the GRU training labels. Independent validation against hardware/FEM is not established. Verify modal convergence and uncertainty limitations rather than claiming an independent external reference.

## 4. Experiment A: excitation and residual decomposition

**Purpose:** Assess frequency-dependent physical significance of L2-minus-L1 residual, independently of held-out controller tests.

Frozen final notebook's probe frequency grid [0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5] Hz; three seeds per frequency; 5 s probe duration; prescribed micro-excitation band in identification-style L2 rollout (`initial_modal_amp=0`, intermediate region). It is **not a standalone pure open-loop prescribed-kinematic solution**: the probe executes a feedback-driven L2 identification rollout with a catenary-compensated behavior controller and injected endpoint excitation. This distinction must be explicit in paper text and plots. Keep the existing protocol for reproduction; a separate kinematically prescribed comparison would be a distinct supplementary experiment, not a reinterpretation of historical results.

At every accepted trial log `Delta h_par`, `Delta h_dyn`, `Delta h_tot`, RMS magnitudes, ratio, conditioning, feasibility and episode rejection reasons. Preserve acceptance/rejection counts by frequency. Select frequency split on validation data only: first frequency with median `rho_dyn>=0.5` AND median dynamic force RMS >=5 N; historical selected crossover = 2.5 Hz. Explain nominal first-mode estimate around 3.74 Hz versus sharp observed 2.5 Hz rise by examining actual cable-specific tensions, lengths, modes and excitation spectrum; do not invent resonance mechanisms.

Historical archived median ratios: about 0.158, 0.161, 0.094 at 0.5/1.0/1.5 Hz, 0.384 at 2 Hz, 0.916 at 2.5 Hz, then 0.851,0.870,0.989,0.937 at 3.0/3.5/4.0/4.5 Hz. Reproduce using logs rather than copying values as new outcomes.

**Figure outputs:** model hierarchy and force-residual decomposition; ratio and absolute dynamic RMS versus frequency; optional modal frequency/trajectory context. Figures without in-image titles, include units and figure captions in manuscript.

## 5. Machine learning specification

Data: separate trajectory-level deterministic seed blocks for train (64), val (12), gate_val (6), IID test (12), transient test (8), frequency OOD (8), parameter OOD (8); 6 s each in PAPER mode; reject and audit infeasible/unstable episodes. Actual feature tensor is per cable and includes lengths, length rates, cable direction, relative attachment, endpoint-velocity components, command tension/rest length and nominal catenary force projections; history H=25 plant steps (0.25 s) at 100 Hz, sampled for controller inference every other step. **Correct the earlier casual description '0.5-s history' unless confirmed by an alternate effective sampling definition.**

The main GRU target is **only** `Delta h_dyn = h_L2,true - h_L1,true`, not total residual. Normalize with training-only means/standard deviations; no hidden stiffness/density/damping parameters as inputs. PyTorch trains `memoryless` and `global_gru` models over seeds [11,22,33,44,55], up to 80 epochs, batch size 512, AdamW 8e-4, patience 10, grad clip 5, with validation selection and model checkpoints. A coupled-attention architecture is defined but **not trained in the FINAL notebook**; don't claim it is an evaluated final comparator. Closed-loop GRU seed rotates by paired trial. Compare prediction against zero-dynamic-residual and memoryless baselines on IID, transient, frequency OOD and parameter OOD, reporting force and moment metrics separately.

Historical fast-frequency-OOD GRU force RMSE ~89.44 N versus zero-residual ~94.13 N: improvement is ~4.98%, below the predeclared >=5% threshold; frozen prediction-improvement gate FAILED. Do not call it a passed predictive advantage.

## 6. Experiment B: five-controller matched comparison

All controllers use one L2 flexible-cable numerical plant, common geometry, feedback and an iterative bounded `6x8` allocation QP, common held-out disturbances, plant integration, and common termination rules.

**Methods:**
1. `catenary_qp`: nominal L1 correction `Delta h_cat = h_L1,nom(T) - W T` and no learned/observer residual.
2. `dob_qp`: L1 correction plus a low-pass DOB residual estimate, validation-selected cutoff 1.0 Hz.
3. `residual_qp`: L1 correction plus `global_gru` fast modal-residual estimate.
4. `always_on_hybrid_qp`: L1 correction plus unfiltered sum of DOB and GRU residuals.
5. `slow_fast_composite_qp`: L1 correction plus DOB estimate plus first-order high-pass of the raw GRU estimate; split crossover selected from Experiment A (2.5 Hz).

The existing final notebook **also sets the DOB cutoff within slow_fast_composite_qp to SF_HZ=2.5 Hz**, not the DOB-only validation optimum (1.0 Hz). This is an important component-tuning confound. Keep historical results unchanged, and (as a clearly labeled predeclared targeted ablation) run one fair comparator with composite DOB cutoff held at 1.0 Hz while preserving GRU high-pass cutoff 2.5 Hz. Optionally run DOB-only at 2.5 Hz to isolate cutoff. Do NOT replace or erase the old frozen benchmark or select cutoffs after seeing the new held-out tests. Define any new ablation as sensitivity/diagnostics, not a new confirmatory superiority trial.

**Command:** solve `min_{Tmin<=T<=Tmax} 0.5||W T - (h_des - Delta h_cat - Delta h_comp)||_weighted^2 + smooth/reference tension regularization`; preserve exact normalization/weights, optimizer and slack definition from source. Command may be physically infeasible, so allocator tracks normalized wrench residual and active bounds. The original final notebook recomputes cable rest length from commanded tension at every physics step, **not** a fully validated winch/servo dynamical model; it should not be described as full actuator dynamics. Report commanded tension and actual elastic tension separately; physical max 932.32 N can exceed the separately enforced 900 N stress command bound without implying hardware rating violation.

**Scenarios:** nominal, slow_uncertainty, transition_chirp, fast_dynamics, mixed_disturbance (the main five), plus boundary_constraints as separate stress. 20 paired trials/each × 5 methods × 6 conditions = **600 method-specific closed-loop episodes**, with 120 proposed-method episodes; 8 s active motion + 1 s warmup; plant 100 Hz/controller 50 Hz. Same scenario and trial seed for every method; held-out seed blocks distinct from training and validation. Record all completed/terminated episodes, no silent discards. Transition primary RMSE uses only t>=4.0 s, whereas its full-horizon `pos_rmse` includes all t>0; all other scenarios use full horizon. Both metrics should be reported and clearly labeled; earlier sample table values (~0.07915 DOB transition) use **primary_pos_rmse**, not necessarily full-window RMSE.

## 7. Statistical plan, frozen claim interpretation

Primary outcome: paired `primary_pos_rmse` in metres per completed trial, emphasizing the 3 dynamic cases; include raw full-horizon `pos_rmse` alongside for transparency. Completion rate and failure-aware RMSE MUST be reported; avoid selection bias by dropping incomplete episodes. Per-pair relative change for proposed vs comparator: `100*(RMSE_comparator - RMSE_proposed)/RMSE_comparator`; positive means proposed is better. **Mean of 20 paired relative percentages differs mathematically from ratio of two mean RMSEs.** Historical mean relative improvements vs DOB are -8.99%, -5.28%, -3.51% for transition/fast/mixed, whereas ratios of aggregated means give different percentages. Name the aggregation everywhere.

Original final statistical protocol: 20 paired trials, 4000 paired bootstrap resamples for the mean within-scenario relative difference, one-sided paired Wilcoxon (alternative baseline > proposed) and Holm correction *over 5 scenarios within each comparator*. This one-sided test was intended to substantiate **proposed superiority**; failure to reject cannot establish that DOB is statistically superior. For the neutral comparative manuscript, retain historical one-sided tests as provenance and add **two-sided paired tests/CIs**, with an explicit primary hypothesis/comparison family and multiplicity adjustment. If objective is whether DOB is better, analyze signed paired differences and their CI; do not infer significance from p=1 on the wrong one-sided alternative. Prefer paired bootstrap/within-scenario CIs and effect sizes, and distinguish exploratory sensitivity tests from confirmatory.

Secondary metrics: position full-horizon RMSE and 95th percentile, orientation RMSE, integrated 2.5–5.5 Hz end-effector error PSD power computed with the original 100 Hz sampled error components and Welch estimator, commanded/actual tension extremes, RMS tension-rate based on 50 Hz commands, per-step QP active-bound fraction, normalized wrench-allocation residual (mean, 95th percentile, max), compensation saturation, modal slope, 95th percentile per-update execution time. Timing on Kaggle GPU/CPU is **environment-specific**, not proof of real-time guarantees on robot hardware.

## 8. Acceptance criteria: separate physical validity, execution validity and scientific hypothesis

**Hard correctness checks, needed for defensible numerical evidence:**
- full finite states/forces/features and coherent physical units/sign conventions; positive lengths; orientation/inertia checks; bounded commanded tensions; no unreported infeasible/terminated episodes; all scripts/configs/checkpoints/data present; checksum manifest and archive integrity;
- catenary endpoint residual tolerance 1e-5 m (historical actual max 8.213e-11 m);
- adequate time step/modal/solver sensitivity; verify whether discretization changes the central effects;
- report actual tensile force and stress test safety separate from commands;
- repeatable metrics from raw exported logs, no manuscript numbers inserted manually.

**Declared performance hypotheses in historical FINAL experiment (do not redefine after seeing results):**
- physics separation: low median ratio <=0.35, high max >=0.50 and high dynamic RMS >=8 N (historically PASS);
- fast-GRU prediction <=0.95 × zero baseline on frequency OOD (historically FAIL: 89.44 vs 94.13 N);
- proposed 120/120 completed episodes (PASS); stress active bounds and no command violations (PASS); ordinary QP normalized-slack p95 <0.35 (FAIL: max 0.699);
- per-update ordinary latency p95 <20 ms and stress <25 ms (PASS: 18.50 and 19.24 ms, though near the ordinary deadline);
- proposed >=8% tracking improvement in at least 2 of 3 dynamic scenarios, pooled >=8% with CI strictly positive, and positive Holm-corrected significance (ALL FAIL); historical pooled -5.93% [−7.03,−4.88];
- frequency-band >=10% vibration-band reduction in at least 2 of 3 dynamics cases (FAIL: 10.3%, 7.0%, 2.4%); **a 10.3% gain in one case does not mean overall gate passed**;
- no material nominal degradation (PASS) and comparable slow-uncertainty performance (PASS).

**Decision rules:** Hard correctness failure = STOP/repair and rerun relevant checks. Scientific performance-gate failure = KEEP NEGATIVE RESULTS and narrow claim, not redesign after test. High QP slack = report constrained inability and analyze it; do not hide. New diagnostics should be labeled additional exploratory tests with independent seeds and source version IDs.

## 9. Additional limited verification before new full Kaggle production run

Priority A (no new physics campaign): offline recompute of historical metric tables, paired percentages, frequency-band power and reported gate statuses from exported CSV; inspect any plot titles and remove in-image headings for manuscript figures; check `.pt` checkpoints, normalizers, compressed raw logs, and code availability in ZIP.

Priority B (small targeted tests, justified):
1. Controller tuning confound ablation: Composite with DOB=1.0 Hz and split=2.5 Hz vs historical composite DOB=2.5 Hz and split=2.5 Hz; DOB-only 2.5 Hz as matched control.
2. Causal diagnostic for GRU: feature/label leakage check, true `Delta h_dyn` versus predicted GRU residual on the same trials, and whether 2.5 Hz transition is consistent with individual cable modal frequencies despite reported ~3.74 Hz representative mode.
3. Optional true-dynamic-residual **oracle** controller, explicitly labelled unattainable ideal bound, with same allocator, not to be confused with the already saved `oracle_best_fixed_gap.csv` (which is an ex-post *best conventional comparator per trial*, not a dynamic-residual oracle).
4. Time step and mode-count sensitivity on a small representative subset. If material differences appear, reconsider all results based on the actual evidence.

If full retraining is unnecessary and the saved models plus normalizers reload, prefer evaluation-only repeats. If the original checkpoint cannot be loaded, document the necessity for retraining instead of silently changing it.

## 10. Kaggle/Codex software handoff requirements

Target Kaggle GPU T4, with 2x T4 if available; code must also work with one T4 and a CPU fallback for diagnostic tests. PyTorch uses GPU for training; SciPy/NumPy catenary, QP and rigid dynamics remain CPU unless scientifically and numerically validated ports exist. Do not promise 100% error-free execution; provide smoke/validate/paper stages with fail-fast checks and checkpoint-resume.

Codex deliverables: version-controlled scientific package; one master Kaggle notebook; tests covering math/units/geometry/catenary/QP/transition definitions/seed separation/metric reproducibility; frozen YAML/JSON config; full training/checkpoint selection; all raw 100 Hz trajectories plus 50 Hz controller actions, hidden-parameter audit, GRU predictions/training logs, tension and modal histories, allocation residuals, scenario outcomes, paired trial tables, bootstrap/Wilcoxon results, figures (PNG/PDF), reproducibility report, dependency manifests, README, limitations, checksums.

Kaggle must write the final self-contained archive to `/kaggle/working/ElCon_EE_2027_Final_Results.zip`; create via Python zipfile; verify `ZipFile.testzip()==None`, every required artifact included, no zero-byte critical file and no swallowed exception; show exact final path in notebook. Include code/configs as well as results so co-authors can independently reproduce analysis. Avoid saving only paper summaries or only `.ipynb` output cells.

**Stop condition for Checkpoint 1:** scientific specification is finalized, original findings and failed gates preserved, and all requested additional tests explicitly marked confirmatory versus exploratory. **Stop condition for Checkpoint 2:** Codex has produced and locally checked runnable code with test evidence. **Checkpoint 3:** Kaggle full run produces a verified ZIP and CSV-verifiable results. **Checkpoint 4:** manuscript claims reconciled to regenerated data.

## 11. Critical distinctions for manuscript writing

- Simulation-based *verification* is not empirical validation. L2 is not FEM or physical truth.
- The frequency ratio is a dynamic/total **norm ratio**, not a partition of energy.
- The final controller uses a first-order high-pass of GRU on top of DOB, not a switchable regime classifier.
- Comparing only mean RMSE obscures signed paired changes and trial variability.
- `oracle_best_fixed_gap.csv` is a post-hoc comparison across the fixed controllers, **not** the perfect dynamic-force oracle.
- Main controller numbers are primary RMSE, with a special 4-second onward window for transition chirp; always disclose this rule.
- Changing cutoffs or training after test means a new experiment and must be clearly segregated from the archived frozen protocol.

This document is the scientific-design handoff. It does not claim to have rerun the full Kaggle experiment or independently verified published physical parameter source documents.
