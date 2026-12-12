# Controllers and validation choices

All methods use the same measured-state inverse-dynamics/PD desired wrench, nominal catenary correction and bounded tension allocator. The table below lists additional compensation before the normalized cap.

| Method | Added estimated wrench | DOB cutoff | GRU handling |
|---|---|---:|---|
| Catenary-QP | Zero | â€” | â€” |
| DOB-QP | DOB | 1.0 Hz | â€” |
| GRU-QP | GRU | â€” | Full |
| Always-on DOB+GRU-QP | DOB plus GRU | 1.0 Hz | Full |
| Frequency-split DOB+GRU-QP | DOB plus high-pass GRU | 2.5 Hz | 2.5 Hz high-pass |

For the six DOB cutoff candidates 0.5, 1, 1.5, 2, 3, and 5 Hz, average the validation score over two trials per ordinary scenario. The score is position RMSE plus 0.12 times orientation RMSE in rad. A failed trial scores 10. Use 5 s active motion and 0.5 s warmup. Select the strongest fixed comparator on a separate validation seed block with the selected DOB cutoff. Both selections favored 1.0 Hz DOB-QP as the reference. The main composite uses a separately selected 2.5 Hz cutoff from Experiment A, including its DOB cutoff. Thus the main comparison does not isolate the effect of adding the GRU alone.

The exploratory cutoff comparison varies DOB cutoff while holding the GRU high-pass at 2.5 Hz. The diagnostic oracle evaluates the true L2-minus-L1 residual at matched state and uses the shared capped allocation. It estimates ideal-residual headroom in that structure. See FINAL_MODEL_EQUATIONS.md for update ordering, solver tolerances, and the exact observer signs.
