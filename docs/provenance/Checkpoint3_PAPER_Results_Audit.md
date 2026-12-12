# ElCon-EE 2027 PAPER results audit

Reviewed on 10 November 2026. The downloaded production archive in `new_results` is the evidence of record for this audit.

## Integrity and provenance

| Item | Verified result |
|---|---|
| Production archive | `ElCon_EE_2027_Final_Results.zip`, 4,337,739,445 bytes |
| Archive SHA-256 | `ec9e503388799be3dd8f6725a99ac204935add062f41bdd77d35c67a3f7b93ef` |
| Run identity | `d9256752d7cda39bd493`, PAPER, two Tesla T4s, PyTorch 2.11.0+cu130 |
| Integrity | All 2,601 manifest members matched SHA-256 and passed the ZIP member CRC checks. The file inventory was unique and the source hashes matched the run identity. |
| Local replay | Recomputed all 600 trial metrics from raw CSVs, 800 paired rows, 44 prediction summaries, and all 25 accepted excitation probes. Rebuilt the paired vibration results and all 18 gate decisions. |
| Execution | All 600 planned trials accounted for, 598 complete. The composite completed 120/120. The archive includes 69 exploratory diagnostic episodes. All 16 runtime physics checks passed. |

Replay was a read-only CPU check of the archived data. The archive checksum distinguishes this downloaded artifact from other executions with the same deterministic run identity.

## Main tracking result

The validation-selected fixed comparator was DOB-QP at 1.0 Hz. The main composite used the validation-derived 2.5 Hz split and a 2.5 Hz DOB cutoff. Each ordinary scenario had 20 matched pairs. The neutral primary family uses two-sided Wilcoxon tests of paired RMSE differences and Holm correction across five ordinary scenarios. The percentage column is the mean of individual paired changes, with a percentile bootstrap interval from 4,000 resamples. Positive percentages favor the composite.

| Scenario | DOB primary RMSE, mean (m) | Composite primary RMSE, mean (m) | Mean paired change (95% CI) | Two-sided Holm p |
|---|---:|---:|---:|---:|
| Nominal | 0.053289 | 0.053314 | −0.10% [−0.22%, +0.01%] | 0.461 |
| Slow uncertainty | 0.054735 | 0.054557 | +0.32% [−0.47%, +1.15%] | 0.461 |
| Transition chirp | 0.079148 | 0.085289 | −9.37% [−13.03%, −6.62%] | 1.53e−5 |
| Fast dynamics | 0.199649 | 0.208863 | −5.21% [−6.41%, −4.05%] | 9.54e−6 |
| Mixed disturbance | 0.146069 | 0.151138 | −3.47% [−4.33%, −2.66%] | 1.53e−5 |

Transition uses the prespecified 4–8 s window. Over the full 8 s motion window, mean transition RMSE was 0.071978 m for DOB and 0.075400 m for the composite. The pooled mean change across the three dynamic scenarios was −6.01% [−7.40%, −4.82%]. DOB had lower primary tracking error in those three settings. The nominal and slow-uncertainty comparisons showed small effects with intervals that include zero.

## Residual significance, prediction, and band power

- The excitation sweep selected 2.5 Hz without the fallback. The median dynamic-to-total force RMS ratio rose from 0.384 at 2.0 Hz to 0.916 at 2.5 Hz, where median dynamic-force RMS was 21.7 N. This describes the tested simulation and excitation set. Cable-specific first-mode variation and the measured PSD peaks leave the resonance mechanism unresolved. Twenty-five of 27 planned probes were accepted. The rejected 2.0 and 4.5 Hz probes crossed the orientation envelope.
- The GRU reduced frequency-OOD force-vector RMSE from 92.17 N for the zero predictor to 88.73 N, a 3.73% reduction against the predeclared 5% threshold. The zero predictor had lower RMSE on the other three test splits. Frequency-OOD results cover eight accepted trajectories out of 16 attempts under the frozen rollout screening rules.
- At the frozen 100 Hz plant step, the composite reduced 2.5–5.5 Hz error power versus DOB by 9.71% [4.65%, 14.44%] for transition and 6.87% [4.23%, 8.83%] for fast dynamics. The two-sided Holm p-values were 0.00234 and 0.000839. The mixed-disturbance estimate was 2.13% [−1.01%, 5.00%], with adjusted p = 0.316. The predefined practical gate of at least 10% mean reduction in two dynamic scenarios failed.
- The catenary-only sensitivity pilot changed absolute band power by −23.55% in transition and −19.09% in fast dynamics when halving the timestep. Tracking RMSE changed by under 1% in both. The effect of timestep on the *relative* controller band-power differences remains open.

## Stress, diagnostics, and performance gates

Both terminations occurred on boundary-stress seed 20966037. Catenary-QP and GRU-only QP stopped on post-integration wrench conditioning. Reconstruction from the raw pre-step states and accelerations gave condition numbers of 577.76 and 3255.41 at the rejected updates, above the configured limit of 500. The last accepted samples were at 6.85 s and 6.89 s. The other controllers completed the same seed. These are reported safety-envelope outcomes. Across all trials, commanded bound violations were zero and 855,941 QP solves returned zero solver failures.

Report the stress case separately with both completion and the prespecified failure-aware RMSE. Across all 20 stress trials per method, failure-aware mean RMSE was 0.47275 m for catenary-QP, 0.48059 m for GRU-only, 0.40313 m for DOB, 0.41210 m for the always-on hybrid, and 0.40304 m for the composite. Completed-only catenary and GRU-only means were 0.39285 m and 0.40264 m over 19 trials each.

The ordinary composite maximum per-trial p95 normalized allocation slack was 0.7055 against the 0.35 gate. Its maximum ordinary controller-only p95 latency was 24.53 ms against 20 ms. Its boundary controller-only p95 was 22.27 ms against 25 ms and passed in this archive. Seven of 18 scientific gates failed. The headline tracking, prediction, and practical band-power failures should remain visible. Execution timings describe this Kaggle runtime.

The independent cutoff diagnostic suggests bandwidth matters. Holding the GRU high-pass at 2.5 Hz while reducing composite DOB from 2.5 to 1.0 Hz changed mean paired tracking RMSE by +8.18% in transition, +5.03% in fast dynamics, and +2.13% in mixed disturbance. The same-state truth oracle improved tracking versus GRU-only on the transition diagnostic, with a mean paired change of +40.6%. These diagnostics have three pairs per scenario and remain exploratory.

## Manuscript next step

1. Draft the methods and results around the validation-selected DOB baseline, the matched seeds, the frozen evaluation windows, and the primary paired analysis. Use the Experiment A force-residual and Experiment B tracking figures already in the archive.
2. Lead with the trade-off. Stateful cable dynamics contributed materially in the tested frequency region. The learned composite reduced targeted-band error power in two scenarios, while DOB achieved lower primary tracking error in the dynamic scenarios. Present the bandwidth and oracle runs as diagnostics of that result.
3. Add the paired effect-size table, a separate completion and failure-aware stress table, and a short sensitivity limitation. If a strong claim about discretization-robust vibration benefit is needed, use a matched smaller-timestep comparison of DOB and composite. The present catenary-only pilot supports a qualified claim at the frozen step.
