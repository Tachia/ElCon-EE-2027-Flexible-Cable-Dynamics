# Figure processing record and caption text

## F1

Median and observed range of dynamic-to-total force RMS and absolute dynamic-force RMS across accepted same-state excitation probes. The dotted horizontal line is ratio 1. The dashed vertical line marks the validation-selected split. Two rejected probes remain in the audit and summary count. Figure source is validation_excitation_map.csv and Experiment_A_Probe_Summary.csv.

## F2

Mean primary position RMSE across five controllers and representative transition-chirp tracking errors for DOB-QP and split DOB+GRU. Each ordinary mean uses 20 completed trials. Transition primary RMSE uses the shaded 4â€“8 s window. The raw history is matched by trial seed. Position error is the Euclidean norm of the three logged components.

## F3

Summed three-axis transition tracking-error PSD averaged across 20 matched seeds per method, and mean paired changes in 2.5â€“5.5 Hz power with 95% percentile bootstrap intervals. Positive favors the split composite. The 10% dashed line is the practical gate magnitude. Display shows a frequency subset and computes inference from the full prescribed active horizon and exact band bins.

## F4

Commanded and realized L2 platform-end tension for representative boundary-stress cable 2, with normalized allocation slack and fraction of commands within 2 N of a box bound. The dotted command limits are 150 and 900 N. Command bounds and realized tensions are distinct. QP diagnostic samples are taken at 50 Hz and command holding is shown by step traces.

## F5

Representative held-out frequency-OOD dynamic force component and vector-RMSE benchmark by split. The selected model seed and trajectory are median-based. True, predicted, and zero traces use the actual online-indexed sequence targets. Markers in the summary show model-seed means and error bars show observed seed ranges. Zero has one deterministic prediction per split.

## Provenance

Extraction comes from the verified PAPER archive via ingest_paper.py. Original ZIP-member identities and SHA-256 values are in EXACT_COPY_INDEX.csv and ARCHIVE_MEMBER_INDEX.csv. Derived trace selection, spectral parameters and figure input column mappings are in the scripts and FINAL_STATISTICAL_METHODS.md. Publication PDF pages were rendered with Poppler for visual inspection. PNGs have 600 dpi metadata. The rendered views are QA intermediates.
