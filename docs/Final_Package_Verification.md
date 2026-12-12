# Final package verification

## Verified with lightweight local CPU tests

- 16 automated tests passed. The final package exercised the unchanged numerical kernels and all three new tests for oracle isolation, recovery integrity, and effect-size aggregation. Local execution used CPU with CUDA devices hidden.
- SMOKE paused after two complete five-controller groups and published a checksummed recovery ZIP. A separate process restored it into a fresh output directory. The ten committed trial records, their raw files and the deterministic run identity matched byte for byte after resume.
- The restored SMOKE completed 30/30 main episodes and all 27 diagnostic episodes, including nine oracle-headroom runs and matched controls. The new static balance checks reported residual accelerations below 8e-11 m/s² and 4e-11 rad/s². All 16 runtime physics checks passed.
- A second replay extracted the categorized results ZIP, verified its contents and reproduced 30 trial rows, 36 paired rows, 12 prediction summaries and both accepted probe residuals. The archive contains all eleven numbered categories and 365 hashed files. SHA-256 of the smoke ZIP is `24f2343db4a15c651b0b1fc054f1ae607d9216a0cdb9c6d71297cde3962f0e8e`.
- One five-second 2.5 Hz probe on the frozen seed 20561431 reproduced the archived 29.467393 N dynamic force RMS and 0.916114 ratio within 1e-6 relative tolerance. Median first-mode frequencies across cables ranged from 2.187 to 4.519 Hz, compared with the 3.739 Hz nominal verification estimate. This probe alone cannot attribute the crossover to resonance.
- The previous full-horizon CPU preflight and 600-episode archived replay remain documented in `Checkpoint2_Verification.md`. The final revision was checked with the reduced SMOKE profile and isolated numerical tests. Its revised VALIDATE and PAPER profiles are for Kaggle.

## Awaiting execution on Kaggle

An authorized remote T4 session was unavailable. Fresh Kaggle dependency resolution, actual one- and two-T4 execution, GPU recovery, free-tier wall-time and storage behavior, and the final 600-episode PAPER archive are unverified. Run SMOKE and VALIDATE before PAPER. The reduced archive contains verification outputs only. A PAPER report will derive its RQ1–RQ6 answers from the new saved measurements.

The independent baseline sensitivity pilot changed 2.5–5.5 Hz power by 19–24% when halving the integration step, while primary RMSE changed by under 1%. The effect on relative controller band-power benefits is unresolved.
