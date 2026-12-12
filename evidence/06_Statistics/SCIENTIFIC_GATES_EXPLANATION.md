# Scientific gate outcomes

SCIENTIFIC_GATES.csv retains the exact 18 recorded gates and their measured details. Eleven passed and seven failed. The runtime physics suite is separate, with 16/16 checks passed. The 600 planned episodes were recorded, 598 completed, and both terminations were reconstructed from the saved raw states.

| Failed gate | Frozen rule and PAPER outcome |
|---|---|
| Frequency-OOD prediction | GRU force RMSE must improve on zero by at least 5%. Actual gain 3.73%. |
| Ordinary QP slack | Maximum per-trial p95 below 0.35. Actual 0.7055. |
| Ordinary controller latency | Maximum per-trial p95 below 20 ms. Actual 24.53 ms. |
| Dynamic tracking wins | At least two scenarios with mean paired improvement of 8% or more. Actual zero. |
| Pooled tracking gain | Mean improvement at least 8% with positive CI lower limit. Actual âˆ’6.01% [âˆ’7.40%, âˆ’4.82%]. |
| Statistically supported gain | Frozen one-sided adjusted p below 0.05 in a dynamic scenario. Actual minimum p was 1.0. The neutral two-sided analysis supports lower DOB RMSE in all three dynamic settings. |
| Dynamic band power | Mean reduction at least 10% in two dynamic scenarios. Actual 9.71%, 6.87%, and 2.13%. |

The pass outcomes include force-residual separation, composite completion, active stress constraints, command bounds, realized tension checks, compensation saturation, catenary compatibility, boundary controller latency, nominal non-degradation, and comparable slow-uncertainty RMSE under the frozen rule. The boundary gate uses controller-only latency of 22.27 ms against 25 ms. Total update latency includes additional work and has a separate column. The ordinary deadline and slack misses are substantive performance limitations.
