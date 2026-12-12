# Known limits and review findings

These are limitations of the executed benchmark, not reasons to replace unfavorable results.

- The main DOB and split observers use different cutoffs (1.0 versus 2.5 Hz). Diagnostics at equal bandwidth are exploratory, not a new confirmatory superiority claim.
- The frequency test changes trajectory and orientation settings as well as excitation band. The parameter-matched test region differs from training.
- Startup repeats the first pose and derivative references, which can retain nonzero derivative values during a pose hold.
- A source-only check of the 120 main references found maximum reference acceleration 6.1113 m/s²; 16 exceed the nominal 5.4 m/s² target and one exceeds 6 m/s². Maximum reference speed was 1.1925 m/s. This checks desired trajectories, not actual platform acceleration. The historical scaling code remains unchanged and is not represented as a strict acceleration-limit guarantee. Exact review values are in evidence/09_Diagnostics_and_Verification/review_reference_envelope_check.json.
- Relative controller band-power robustness under paired smaller-timestep integration, modal-order convergence, hardware performance and sensitivity to the 5 m missing-sample penalty are not established.
- Hard real-time execution is not established by the archived Kaggle timing, whose maximum ordinary controller-only per-trial p95 is 24.53 ms against a 20 ms period.

The immutable simulation module hashes match the production run. New preparation code adds verification/retraining commands and clearer publication labels; it does not patch the executed physics or change archived numerical outcomes.
