# Final package audit and implementation plan

This revision builds on the Checkpoint 2 audit and the complete frozen protocol. The earlier notebooks, precursor dataset, and five archives retain their original hashes and scientific roles. The two V3 ZIPs are duplicate provenance. FINAL is the numerical and statistical baseline. The archived weights can be replayed with their 50 Hz input stride. Production trains afresh because the frozen 100 Hz history semantics differ. No archived artifact is a runtime dependency.

| Component and origin | Existing implementation and evidence | Final package work and verification |
|---|---|---|
| V2 hierarchy, V2.2 continuation/rescue, FINAL world-frame model | Physics kernels, geometry/Jacobian and KKT tests, 320-case preflight | Add coupled static force-balance check and export physical constants with solver settings. |
| FINAL feedback excitation map | Paired same-state L1/L2 traces and independent validation seeds | Retain the sweep, export complete spectra, rate and amplitude summaries, and compare the regenerated PAPER map with the archived map. |
| V3 dynamic-only label, FINAL GRU and memoryless model | Causal samples, trained-only scaling, epochs and model reload tested | Add signed bias, within-trajectory temporal correlation, magnitude capture and initialized-weight provenance. |
| FINAL five-controller benchmark | Held-out paired seeds, noise matching, raw files and completed/failure-aware statistics | Record inference timing, QP status, dynamic endpoint excursions and achieved wrench. Preserve the six scenarios and all 600 planned episodes. |
| FINAL DOB tuning confound | Independent 1.0/2.5 Hz comparisons | Keep cutoff comparisons and add a separate truth-residual controller with matched GRU-only and catenary controls. Test that truth never enters ordinary controller paths. |
| FINAL sensitivity and negative gates | Independent CPU pilot showed band-power sensitivity to step halving | Preserve plant clocks. Carry the unresolved comparative sensitivity into the result report. |
| FINAL relative percentage and paired Wilcoxon | Archived 600-trial replay and signed two-sided analysis | Export both percentage aggregations and exact historical reconciliation. Add RQ1–RQ6 report populated only from saved measurements. |
| Previous source ZIP and notebook | Independent bootstrap verified locally, CUDA path previously unverified | Add a deterministic identity, committed-trial inventory, resumable matched-pair chunks, verified transfer and a categorized results ZIP. Test interruption/restart in a fresh local directory. |

Implement the diagnostic and telemetry first, then the report and export contract, then the recovery path and notebook. Run CPU-only unit checks and a small end-to-end recovery/replay. The 600-trial run and actual T4 smoke/validation require an authorized remote Kaggle session. The laptop's GPU and unrelated research processes are outside the scope of this work.

