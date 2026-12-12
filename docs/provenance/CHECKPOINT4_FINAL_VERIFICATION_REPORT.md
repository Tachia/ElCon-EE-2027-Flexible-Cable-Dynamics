# Checkpoint 4 final verification report

## Evidence identity and protection

The read-only source was `new_results/ElCon_EE_2027_Final_Results.zip` (4,337,739,445 bytes), PAPER run `d9256752d7cda39bd493`. Its SHA-256 matched Checkpoint 3 before intake and again after the analysis.

```text
ec9e503388799be3dd8f6725a99ac204935add062f41bdd77d35c67a3f7b93ef
```

The ZIP directory and 2,601 archived manifest hashes reconciled with the production layout. The full archive fingerprint binds the referenced files to the Checkpoint 3 member audit. An independent final pass reread and verified each of 382 exact extracted copies against its source member and recorded hash. It also verified six separately copied workspace originals and their corresponding copies. The executed Python module identities match the archived run and T4-corrected source ZIP. Original data and code were accessed read-only. The organized package uses the original archive as an immutable reference for large arrays and histories.

## Numerical replay

| Check | Result |
|---|---|
| Control histories | Replayed all 600 logs with the frozen metrics. Verified 598/600 completed and 120/120 for the split composite. |
| Stress | Preserved both terminations on seed 20966037. Reconstructed rejected-step condition numbers 577.76 at 6.860 s and 3255.41 at 6.900 s against limit 500. |
| Paired statistics | Matched all 800 paired rows, archived paired summaries, and the tracking and band-power comparisons. |
| Independent ordinary comparison | Recomputed signed-axis RMSE, transition primary RMSE, and Welch power from 200 exact raw logs. Independently matched the DOB versus composite bootstrap intervals and two-sided Holm-adjusted p-values for both outcomes. |
| Experiment A | Replayed 25 accepted probes and preserved two rejected candidates. Independently verified the ratios and RMS from the selected force vectors. Verified the 0.384 to 0.916 median change at 2.0 to 2.5 Hz and 21.7 N median dynamic-force RMS at 2.5 Hz. |
| Prediction | Recomputed 44 held-out summaries from archived arrays. GRU's 3.73% frequency-OOD force-RMSE gain over zero missed the 5% gate. |
| Diagnostics and gates | Preserved 69 diagnostic episodes and all 16 passed archived runtime physics checks. Reproduced all 18 scientific gate decisions, including seven failures. |

The exact dynamic-scenario DOB versus composite primary means were 0.079148 versus 0.085289 m for transition chirp, 0.199649 versus 0.208863 m for fast dynamics, and 0.146069 versus 0.151138 m for mixed disturbance. Mean paired changes for the composite were −9.37%, −5.21%, and −3.47%. The corresponding target-band reductions were 9.71%, 6.87%, and 2.13%. The first two reductions were statistically detectable at the frozen timestep. The practical improvement gate failed. The mixed-disturbance interval crossed zero. Nominal and slow results, the full-horizon transition outcome, and the two adverse boundary trials remain in the evidence.

## Figure and table regeneration

All five figure groups and all seven table pairs were regenerated from selected data, together with the two extended numeric tables. The independent verifier reproduced all 31 primary output files byte for byte in the organized folder and again after clean extraction of the compact ZIP. The verifier also checked the seven LaTeX table structures. A LaTeX compiler was unavailable locally, so IEEE template compilation remains to be checked during manuscript integration.

Poppler rendered and visually checked the five one-page PDFs at the intended dimensions. The single-column figure is 252 pt wide and the double-column figures are 515.52 pt wide. The five SVG files parsed as SVG. Each PNG has 600 dpi metadata to rounding precision. Unit labels distinguish position error in meters, tracking-error density in square meters per hertz, forces and tensions in newtons, and dimensionless ratios. Plotting uses exact data samples, reproducibly selected median-based examples, observed ranges or bootstrapped intervals as indicated, and the frozen Welch estimates. It introduces no synthetic samples or smoothing. The plotted frequency extent is a display selection, command steps depict the zero-order hold, and the F5 summary axis uses a logarithmic scale. The figure selections and captions document those choices. F4 illustrates a completed stress pair and Table VI retains both terminations.

## Compact ZIP and local release preparation

The 52,784,651-byte manuscript ZIP contains 343 entries including its SHA-256 manifest. Every declared member was read and checked for size and digest. All 22 exact relative file paths cited in the evidence map were present. The archive includes the drafting guide, equations, verified parameter values, limitations, original selected data, exact paired tables, all publication assets, and the scripts and inputs for local regeneration.

```text
ef0df7f40cbc8c2fa0cfa10ef642733556ac39d32462339b5abc97caee2c78b1
```

The GitHub preparation is local. The candidate source allowlist and compact text scan had no common credential or local user-path hits. The owner still needs to approve contributor, license, rights and deposit decisions. See GITHUB_RELEASE_READINESS.md.

## Scope and open issues

The CPU replay used Python 3.14.3, NumPy 2.4.4, SciPy 1.17.1, pandas 3.0.3, Matplotlib 3.10.8, and Pillow 12.2.0. Analysis ran serially with numerical library threads limited and CUDA hidden. No local GPU, simulator rerun, training, MuJoCo, Blender, or OpenCV was used.

The study is simulation-only. Comparative timestep robustness of the band-power advantage remains open. The bandwidth and oracle studies are exploratory. The archived master and available standalone launcher are retained, and the exact executed modules are identifiable. A separate byte-exact snapshot of the submitted Kaggle editor notebook and an identifiable manuscript draft were unavailable, so notebook snapshot equivalence and draft-equation comparison could not be verified.
