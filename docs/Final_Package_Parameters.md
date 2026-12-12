# Frozen physical and execution parameters

The simulator's source is the exact executable specification. The archive also exports `robot_parameters.json`, the applied experiment config, the validation selections, and the true parameters of each simulation.

| Parameter | Value or range |
|---|---|
| Platform | 79 kg, rigid body with the published O-to-COM transform. Geometry arrays and both inertias are in the result config. |
| Nominal cable | Effective EA 339 kN, line density 0.0685 kg/m. |
| Command | 150–1500 N ordinary, 150–900 N boundary stress, 400 N reference. The cable pull rating is 4150 N. |
| Integrator | 100 Hz plant, 50 Hz controller, eight modes per cable in PAPER, exact local damped oscillator update and midpoint orientation. |
| IID identification material | EA multiplier 0.95–1.05, density multiplier 0.97–1.03, damping ratio 0.006–0.025. |
| Parameter OOD material | EA 0.84–0.90 or 1.10–1.16, density 0.90–0.94 or 1.06–1.10, damping 0.002–0.005 or 0.030–0.040. |
| Slow uncertainty | EA 0.92–0.96 or 1.04–1.08, density 0.96–0.98 or 1.02–1.04, damping 0.008–0.020. |
| Other control scenarios | EA 0.98–1.02, density 0.99–1.01, damping 0.008–0.022. |
| Split DOB and GRU filters | First-order exact sample coefficients. The main composite uses the selected crossover for both its DOB low-pass and GRU high-pass. The independent ablation holds the high-pass at 2.5 Hz. |
| Main test seed block | Master seed 20261031 plus 700000, plus 1000 times scenario index, plus within-scenario trial index. |
| Diagnostics | Cutoff seed offset 900000, coupled sensitivity 930000, oracle headroom 960000. Each uses the existing seed and trajectory functions. |
| GRU | Two 160-hidden-unit recurrent layers and the frozen output head. Inputs use 25 contiguous 100 Hz samples with 50 Hz inference. Only same-state L2-minus-L1 wrench is a label. |

Damping and material draws are uniform inside their stated intervals. In the two-range cases the implementation samples a candidate from each interval and selects between them with equal probability. The QP remains the bounded least-squares formulation with the historical scaling and compensation cap.

