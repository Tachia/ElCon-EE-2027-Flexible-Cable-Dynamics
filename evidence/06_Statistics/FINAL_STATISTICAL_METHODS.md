# Frozen statistical methods

## Pairing and evaluation windows

Pair by exact scenario and trial seed. The ordinary family has five scenarios and 20 complete pairs in each. Boundary stress is reported separately. Position error is the Euclidean platform-reference error at each active plant step. Full-horizon RMSE uses 0â€“8 s of active motion at 100 Hz. The transition primary RMSE uses logged active times at or after 4 s through 8 s, including the samples at both endpoints. All other primary RMSE values use the full active horizon. Warmup is excluded.

For a trial stopped by the safety envelope, the failure-aware RMSE squares observed full-window errors, adds \(n_\mathrm{missing}(5\,\mathrm m)^2\), divides by 800, then takes the square root. The completed-only comparisons use common completed trial pairs. The failure-aware analysis includes all attempted pairs with defined values. Report both endpoints alongside completion counts. Boundary Table VI explicitly gives means for complete trials and failure-aware means across all 20.

## Effect sizes and tests

Per matched pair \(i\), compute \(d_i=b_i-c_i\) and \(r_i=100(b_i-c_i)/b_i\), with DOB or the relevant fixed comparator as \(b_i\) and composite as \(c_i\). Positive favors composite. The headline percent is the average of the individual \(r_i\), with undefined zero denominators excluded. The separate percent from matched group means is \(100(\bar b-\bar c)/\bar b\). These aggregations generally differ. Report primary and full-horizon values separately.

The neutral primary family uses two-sided Wilcoxon signed-rank tests of signed differences and Holm correction across the five ordinary scenarios within comparator and outcome. Primary comparison is composite versus validation-selected DOB. Historical one-sided greater tests are preserved in the CSV. The multiplicity-adjusted p-values and unadjusted percentile intervals are distinct quantities. The exact production implementation uses SciPy defaults other than the alternative. Fewer than five pairs produce no test and identical all-zero differences give p=1. Missing raw p-values count as 1 for Holm adjustment.

Bootstrap intervals take the 2.5 and 97.5 percentiles of 4,000 means from sampling paired effects with replacement. The seed is the master seed plus the zero-based output row before correction. The pooled dynamic gate uses all 60 dynamic pairs and seed master+990. There is no cross-version inference. Archive references are in SOURCE_AND_PROVENANCE.md.

## Frequency-band outcome

The three signed error axes are sampled at 100 Hz. On complete trials SciPy Welch uses DFT-even periodic Hann windows, 256-sample segments, 128-sample overlap, 256-point FFT, per-segment constant detrending, one-sided density scaling and arithmetic averaging of segment periodograms. Bin spacing is 0.390625 Hz. Sum the axis PSDs, retain the existing grid bins from 2.5 to 5.5 Hz inclusive, and integrate by trapezoidal rule. The first and last included bins are 2.734375 and 5.46875 Hz. There is no endpoint interpolation. Use the entire active horizon in all scenarios. The function allows shorter records down to 32 samples and reduces segment length when required. The paired band-power comparisons use common completed trials.

Figure F3(a) averages full per-trial PSDs over the 20 matched transition trials for each method. This display is separate from the pairwise relative analysis in F3(b). The latter reports mean paired percentage changes and bootstrap CIs. The 10% threshold is a practical gate applied to mean reductions in at least two dynamic settings. It is separate from statistical detection. The catenary-only timestep pilot measured changes in absolute power and did not evaluate matched relative controller effects under timestep refinement.

## Reproduction pointers

Production code uses metrics.py functions summarize_control, bandpower_xyz, paired_statistics, bootstrap_ci, signed_test, holm, and scientific_gates. The intake script independently reads all 600 raw CSV histories and checks exact saved trial and paired results. The compact bundle contains all 600 per-trial summary rows, both paired families, and original CSV histories for the 200 ordinary DOB/composite episodes plus selected stress trials. The full source archive supplies the remaining raw logs.
