# Checkpoint 2 implementation record

Version `CP2-100Hz-history-matched-noise`. The historical notebooks and results archives remain the provenance record. New outputs carry a profile, configuration, runtime versions, and source hashes.

## Frozen equations and parameters

- World-frame platform pose refers to O. Eight cable directions point from the attachments to the anchors. The wrench matrix contains force and moment arms about O, so cable length rate is minus its transpose times the world twist. The span is 15 × 11 × 6 m and the nominal mass is 79 kg. The source preserves attachment coordinates, first moments and both inertia sets. Parallel-axis conversion gives the COM inertia. The loaded 200 kg set is retained as provenance.
- L1 integrates the stretched catenary endpoint compatibility equations with distributed weight `mu*g`. The fast solve uses continuation and a physical initial guess, then bounded transformed least squares in `log(H)` and `V0/H`. Nominal effective axial rigidity is 339 kN and line density is 0.0685 kg/m. The accepted endpoint residual is strictly below 1e-5 m. The vertical taut limit accounts for cable weight. Degenerate and unsupported slack limits report failure.
- L2 preserves the final notebook's eight damped transverse sine modes per cable, `omega_n = n*pi/L*sqrt(max(T_static,50 N)/mu)`, and transverse forcing `-2*P_perp*a_attachment/(n*pi)`. The update is exact for local constant coefficients and forcing. The platform advances via constant-acceleration translation and a midpoint world angular rate. End force combines rotated tangent and quadratic modal stretch. The numerical plant is an assumed-mode approximation.
- The allocator uses the original dense SciPy box least-squares QP. Force and moment are scaled by `mg` and `mg*1 m`. Reference and smoothness penalties use `T/1000 N`, with weights 0.02 and 0.05. Bound activity means a tension within 2 N of either bound. Catenary-only runs up to three compensation iterations. Other methods run up to two. All preserve the original 0.25 N convergence threshold and normalized wrench slack definition.
- Commanded tension is held at 50 Hz in closed loop and mapped algebraically to nominal rest length at each 100 Hz plant step. The identification behavior policy computes a 100 Hz command with bounded dither, as in FINAL. The V2.3 dynamic actuator state is outside this model. The warmup reference preserves the FINAL convention of repeating the first reference sample, including its reference derivative entries.
- The DOB low-pass and the GRU high-pass use the original exact first-order coefficients `1-exp(-2*pi*fc*dt_control)`. The GRU high-pass state commits once per update after the final QP iterate. The observer uses a finite difference of successive 50 Hz post-update measured velocities. The frozen normalized combined-residual cap is 0.50.

## Changes from FINAL

| Change | Effect on reproduction |
|---|---|
| 25 contiguous plant-rate inputs with 50 Hz inference | Replaces the archived stride-two windows. A window contains 25 samples and spans 0.24 s from first timestamp to last. Mid-tick closed-loop features use delayed measured state and the held command. A fresh GRU fit uses dynamic-only labels and train-only scaling. |
| Common mixed-case random schedules | All controllers share the main measurement noise and one-step delay by paired seed. DOB post-update measurements have their own deterministic stream, derived from the same trial seed with a stream identifier. This can change the mixed-case trajectories and validation scores. |
| Explicit solver failure status and stricter checks | Catenary, allocation, nonfinite quantities and command-bound faults are reported as numerical faults. Physical envelope terminations remain counted outcomes. The historical synthetic terminal sentinel is excluded from measured samples. |
| Separate raw and scalar logs | Raw plant traces include warmup, signed residuals, controller features, nominal/static/L2 forces, modal amplitudes and velocities. Historical timing is retained, with supplementary observer and hold-history timings. The raw nominal truth-geometry logging solve sits outside the controller timing. |
| Statistical additions | Signed two-sided Wilcoxon, pointwise paired CIs, Holm corrections, a separate failure-penalized analysis and exact per-pair CSV rows. Historical one-sided, best-fixed and performance gates remain. NumPy's removed trapezoidal integration entry point is replaced by SciPy's equivalent. |
| Diagnostic segregation | The matched cutoff comparisons and coupled sensitivity use their own seed blocks. The closed-loop signed GRU diagnostic uses existing held-out trial traces without retuning. Probe spectra compare the acceleration and residual peaks with the cable-specific frequency distributions. |
| Publication and reproducibility | Title-free PNG/PDF figures, portable model weights, atomic epoch and trial files, mode-specific output roots, source/software fingerprinting, and verified ZIP integrity. |

The coupled time-step and mode-count runs compare the catenary baseline in two representative dynamic scenarios. They quantify plant/track sensitivity and do not establish sensitivity of the relative five-controller ranking. The 50 Hz command cadence stays fixed in these runs. The controller timing is host-specific. CUDA/T4 execution and the complete PAPER campaign are part of the Kaggle run.

## Historical audit evidence

`Historical_Archive_Inventory.json` lists the source archives and their hashes. It also confirms that the standalone precursor CSV gzip is byte-identical to its member in the precursor ZIP. `Historical_Verification.json` records matching metrics from 600 historical episodes and a reload of all ten FINAL checkpoints. Historical replay uses the archived 50 Hz history input and its verified train normalizer. The archived negative gates are preserved in the source ZIP and the reproduced CSVs. The archived excitation-map gate was checked from its summary table because the historical ZIP lacks probe trajectories. New probe runs export the raw traces.


Implementation references for the preserved bounded least-squares objective and numerical integration API. [SciPy box least-squares solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.lsq_linear.html), [NumPy 2.0 migration guide](https://numpy.org/doc/2.0/numpy_2_0_migration_guide.html).
