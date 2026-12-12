# Manuscript table index

All tables have exact machine-readable CSV values. Rendered TeX values are rounded for readability. IEEE table or table* floats use standard LaTeX tabular and hline. The supplied fragments can be input into the conference template.

| Table | Reproducible source | Metric and display precision |
|---|---|---|
| I Parameters | robot_parameters.json, experiment_config.json, frozen_selection.json, archived physics.py | SI units. Compact TeX shows essential settings. FINAL_PARAMETER_TABLE.csv lists geometry and code provenance. |
| II Controllers | frozen_selection.json and archived simulate_closed_loop | Nominal catenary on all methods. DOB and high-pass cutoffs in Hz. |
| III Primary tracking | control_metrics_by_trial.csv after raw-log replay | Ordinary complete-trial mean RMSE in m, four decimal places. Transition uses 4â€“8 s. |
| IV Paired tracking | FINAL_PAIRED_RESULTS.csv and paired_trial_differences.csv | Mean of paired percentages, 95% bootstrap CIs to two decimals, adjusted two-sided p to three significant figures. |
| V GRU prediction | prediction_metrics.csv and training summaries | Force and moment vector RMSE in N and NÂ·m. TeX shows force to two decimals. Positive percent change favors GRU over zero. |
| VI Boundary stress | control_metrics_by_trial.csv, episode_failures.csv, RECONSTRUCTED_TERMINATIONS.json | Completion counts, completed-only and failure-aware RMSE in m to three decimals. Constraint activity in percent and rejected condition number to one decimal. |
| VII Gates | SCIENTIFIC_GATES.csv | Exact recorded decision for all 18 gates and details in the CSV. Supplement candidate. |

render_tables.py regenerates all seven pairs of files, the extended Experiment A probe summary with observed ranges and counts, and the Experiment B all-metrics table for all 30 scenario/controller cells. Per-trial metrics and complete-case aggregates include primary and full-horizon tracking, peak and p95 error, orientation, command and actual tensions, tension rate, near-bound activity, allocation and realized wrench residuals, solver status counts, runtime and band power. Counts and failure-aware means in the all-metrics table use every trial. Other aggregates use completed trials. Statistical windows and test definitions are in FINAL_STATISTICAL_METHODS.md.
