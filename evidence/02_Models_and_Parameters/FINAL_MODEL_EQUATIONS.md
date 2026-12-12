# Executed model and controller equations

The source references below are in the archived production implementation under 01_Source_Code/source/codex_project/elcon. Values refer to run d9256752d7cda39bd493. The model hierarchy is a numerical comparison on one simulated plant.

## Frames, geometry, and L0

Let \(p\) be the world position of the platform reference \(O\). \(R\) maps body vectors to world vectors. World-frame twist is \(v=\dot p,\omega\) with \(\dot R=[\omega]_\times R\). For fixed anchor \(A_i\) and body attachment \(b_i\),

$$r_i=Rb_i,\quad B_i=p+r_i,\quad \ell_i=A_i-B_i,\quad L_i=\|\ell_i\|,\quad u_i=\ell_i/L_i.$$

The cable direction points from platform to anchor. Its endpoint velocity is \(v_{B_i}=v+\omega\times r_i\), so \(\dot L_i=-u_i^\top v_{B_i}\). With \(W_i=[u_i^\top,(r_i\times u_i)^\top]^\top\), the length Jacobian is \(-W^\top\) in world twist coordinates and the straight-cable wrench is \(WT\). Wrenches have force first, then moment about \(O\). For arbitrary endpoint forces \(F_i\), \(h(F)=[\sum_iF_i;\sum_ir_i\times F_i]\). See **physics.py → cable_geometry, wrench_from_forces** and robot_parameters.json.

## L1 elastic quasi-static catenary

The reduced actuator relation applied at every plant step is \(L_{0,i}=L_i/(1+T_i/EA_\mathrm{nom})\). The controller uses the same relation with measured geometry for prediction. \(T_i\) denotes a positive commanded tension. The actual elastic endpoint force follows from compatibility.

Suppress \(i\). Let \(X\) and \(Z\) be the horizontal distance and signed vertical anchor displacement from the attachment. With line weight \(w=\mu g\), positive horizontal component \(H\), and lower-end vertical force \(V_0\), \(V_1=V_0+wL_0\). Solve

$$X=\frac{HL_0}{EA}+\frac{H}{w}\left[\operatorname{asinh}(V_1/H)-\operatorname{asinh}(V_0/H)\right],$$
$$Z=\frac{V_0 L_0+wL_0^2/2}{EA}+\frac{\sqrt{H^2+V_1^2}-\sqrt{H^2+V_0^2}}{w}.$$

The platform-end force is \(F^s=H e_h+V_0 e_z\). Continuation and a physical initial guess seed the hybrid root solve. The deterministic rescue solves least squares in \((\log H,V_0/H)\) using scaled endpoint errors. Success requires the unscaled Euclidean endpoint residual below \(10^{-5}\) m. The zero-density/near-vertical branch uses the axial midpoint tension \(EA(L/L_0-1)\) and in the near-vertical case distributes the half-weight \(\mu g L_0/2\) with the signed vertical direction. A non-taut limit is rejected. See **physics.py → elastic_catenary_force, catenary_forces, command_to_rest_length**. PAPER material parameters and solver settings are archived with the robot.

## L2 stateful modes

Each cable retains eight world-vector sine-mode amplitudes \(q_{in}\) and velocities \(\dot q_{in}\). Let \(P_i=I-u_i u_i^\top\), \(a_{B_i}=a_O+\alpha\times r_i+\omega\times(\omega\times r_i)\), and \(T_i^s=\|F_i^s\|\). The implemented assumed-mode evolution is

$$\ddot q_{in}+2\zeta\omega_{in}\dot q_{in}+\omega_{in}^2q_{in}
   =-\frac{2}{n\pi}P_i a_{B_i},\qquad
\omega_{in}=\frac{n\pi}{L_i}\sqrt{\frac{\max(T_i^s,50\,\mathrm{N})}{\mu_i}}.$$

Damping is clipped to \([10^{-5},0.20]\). Let \(f\) denote the forcing RHS, \(q_s=f/\omega_{in}^2\), \(x=q-q_s\), \(u=\dot q\), \(d=\zeta\omega_{in}\) and \(b=\omega_{in}\sqrt{\max(1-\zeta^2,10^{-8})}\). Holding the geometry and forcing over \(\Delta t\), the exact damped oscillator update used is

$$q^+=q_s+e^{-d\Delta t}[x\cos(b\Delta t)+(u+dx)\sin(b\Delta t)/b],$$
$$\dot q^+=e^{-d\Delta t}[u\cos(b\Delta t)-(du+\omega_{in}^2x)\sin(b\Delta t)/b].$$

Both updated vectors are then projected by \(P_i\). Endpoint slope is \(s_i=P_i\sum_n n\pi q_{in}/L_i\). The small-slope elongation is \(\Delta L_i=\sum_n(n\pi)^2\|q_{in}\|^2/[4\max(L_i,10^{-9})]\). With \(T_s=\max(T_i^s,10^{-9})\), \(d_i=F_i^s/T_s+s_i\), and \(\Delta T_i=EA_i\Delta L_i/\max(L_{0,i},10^{-9})\), the L2 endpoint force is

$$F_i^{L2}=[T_s+\max(\Delta T_i,0)]\,d_i/\max(\|d_i\|,10^{-12}).$$

The predicted first modal frequency is \(\omega_{i1}/(2\pi)\). It varies with actual static tension, density and chord length. These approximations supply the simulated dynamic correction. They do not model experimental cable modes directly. See **physics.py → advance_modes_exact, modal_force_correction, dynamic_cable_forces** and config fields n_modes_ref and dt.

## Matched-state residuals and rigid dynamics

Let \(h_N^s\) be nominal L1, \(h_*^s\) be L1 at the sampled true plant parameters, and \(h_*^{L2}\) be L2 at those parameters. The same state and rest-length mapping are used in the residual calculation. Parameter mismatch is \(h_*^s-h_N^s\), dynamic residual is \(h_*^{L2}-h_*^s\), and total residual is their sum. Only the dynamic residual is the GRU target. Experiment A computes the RMS of the Euclidean force norm over each accepted rollout. Its normalized ratio divides the dynamic force RMS by the maximum of the total force RMS and \(10^{-9}\) N. See **identify.py → generate_identification_rollout**, **experiments.py → run_probe**.

Let \(c=Rc_B\), \(I_W=RI_CR^\top\), \(g_W=(0,0,-g)\). Cable and external forces and moments are evaluated about \(O\). The plant uses

$$F_\Sigma=F_\mathrm{cable}+F_\mathrm{ext}+mg_W,\qquad
 \tau_{O,\Sigma}=\tau_{\mathrm{cable},O}+\tau_{\mathrm{ext},O}+c\times mg_W,$$
$$I_W\alpha=\tau_{O,\Sigma}-c\times F_\Sigma-\omega\times I_W\omega,\qquad
 a_O=F_\Sigma/m+c\times\alpha-\omega\times(\omega\times c).$$

\(I_C\) follows from the parallel-axis shift in **physics.py**. **rigid_forward_about_O** implements the equations. **integrate_rigid_state** updates velocities with the instantaneous accelerations, advances \(p\) with the average of old and new linear velocities, and left-multiplies \(R\) by \(\exp([\tfrac12(\omega+\omega^+)\Delta t]_\times)\). The 100 Hz plant calculates modal update and rigid update from the same step acceleration.

## Reference wrench and observer

The measured pose and twist enter a computed-wrench PD law. The commanded translational acceleration about \(O\) is \(a_d+K_p(p_d-p)+K_d(v_d-v)\). Angular acceleration is \(\alpha_d+K_R\operatorname{Log}(R_dR^\top)^\vee+K_\omega(\omega_d-\omega)\). Diagonal values are tabulated in FINAL_PARAMETER_TABLE.csv. Convert to \(a_C^\mathrm{cmd}=a_O^\mathrm{cmd}+\alpha^\mathrm{cmd}\times c+\omega\times(\omega\times c)\). Then

$$F_d=m(a_C^\mathrm{cmd}-g_W),\qquad
\tau_{d,O}=I_W\alpha^\mathrm{cmd}+\omega\times I_W\omega+c\times F_d.$$

For the DOB use post-plant-step measured velocity and angular velocity at successive controller updates. Finite-difference them over 0.02 s to estimate \(a_O,\alpha\). Using the new measured rotation and angular velocity, substitute these into the same inverse Newton–Euler expression to form \(h_\mathrm{req}\). Evaluate nominal L1 wrench \(h_N^s\) at that measured geometry and the currently accepted command. The residual observer is

$$\hat d_k=(1-\beta)\hat d_{k-1}+\beta(h_{\mathrm{req},k}-h^s_{N,k}),\qquad
 \beta=1-e^{-2\pi f_{\mathrm{DOB}}\Delta t_c}.$$

The observer initializes at zero and needs two measurements to update. Its new value is used at the next controller step. Mixed disturbance uses the archived sensor-noise values and a one-plant-step measurement delay for the feedback stream. DOB post-update noise has a separate matched stream. See **physics.py → desired_wrench**, **control.py → simulate_closed_loop, measured_state**.

## GRU and frequency split

Per cable, the input vector has 16 entries in the archived order. They are chord length, length rate, the three world components of \(u_i\), the three components of \(r_i\), the three attachment-velocity projections onto \((u_i,e_{1i},e_{2i})\), commanded tension, rest length, and the three nominal L1 endpoint-force projections in the same basis. **physics.py → ortho_basis** constructs the transverse axes, and **identify.py → cable_features** gives the order. Eight cables give 128 features per time index.

The input history has 25 contiguous plant samples at 100 Hz, with first-to-last span 0.24 s. At startup the earliest available sample pads the left side. Offline sequence endpoints and online predictions occur every two plant steps. The GRU has two 160-unit recurrent layers with 0.05 between-layer dropout. A 160→96→6 linear/GELU/linear head uses the final hidden output. The memoryless comparison uses the final 128-feature sample with widths 256, 192, 96, and 6, with intermediate GELU. Training-only feature moments are taken across training times and cables. The six wrench components have separate training-only target scales. Standard deviations below \(10^{-8}\) become 1. Training minimizes MSE in standardized wrench space. AdamW, clipping, batch size, epochs, and model seeds are in the parameter table. Validation loss selects the saved weights with early stopping and the \(10^{-5}\) improvement criterion. Output is inverse-standardized to N and N·m. See **models.py → GlobalGRUWrench, MemorylessWrenchMLP, fit_scalers, SequenceDataset, train_one, inference_function**.

Let \(g_k\) be the predicted six-component dynamic wrench, \(\gamma=1-\exp(-2\pi f_c\Delta t_c)\). The split controller uses

$$\ell_k=\ell_{k-1}+\gamma(g_k-\ell_{k-1}),\qquad
 g_k^{HP}=g_k-\ell_k,\qquad r_k=\hat d+g_k^{HP}.$$

The low-pass state is committed once at the accepted QP update, using the accepted command features. QP iterations use a provisional update. Across methods the raw additional terms are \(0,\hat d,g,\hat d+g,\hat d+g^{HP}\). The composite in the main test uses both DOB and crossover at 2.5 Hz. The ordinary DOB and always-on hybrid use validation-selected 1 Hz. The residual vector is radially capped at normalized norm 0.5. See **control.py → simulate_closed_loop, bounded_compensation** and frozen_selection.json.

## Tension QP and clocks

The allocation first solves using \(h_d\). It then recomputes nominal sag correction \(d_\mathrm{cat}(T)=h_N^s(T)-WT\), plus the appropriate bounded residual \(r(T)\), and allocates against \(h=h_d-d_\mathrm{cat}(T)-r(T)\). The correction loop uses up to three iterations for Catenary-QP and two otherwise, stopping when the maximum command change is below 0.25 N. Previous-command regularization always uses the previous accepted control update.

With \(S=\mathrm{diag}((mg)^{-1}I_3,(mg\,1\mathrm{m})^{-1}I_3)\), \(T_s=1000\) N, \(T_\mathrm{ref}=400\) N per cable and previous command \(T_\mathrm{prev}\), solve

$$\min_{T_\mathrm{min}\le T_i\le T_\mathrm{max}}\ 
\tfrac12\|S(WT-h)\|^2+
\frac{0.02}{2T_s^2}\|T-T_\mathrm{ref}\mathbf 1\|^2+
\frac{0.05}{2T_s^2}\|T-T_\mathrm{prev}\|^2.$$

Bounds are 150–1500 N, with 900 N upper bound in stress. **physics.py → allocate_tensions** uses SciPy trust-region-reflective bounded least squares, tolerance \(10^{-8}\), up to 120 iterations. The reported allocation slack is \(\|S(WT-h)\|\) from the accepted allocation. It is a normalized residual with no explicit slack decision variable. The plotted active fraction counts cable commands within the source's strict 2 N near-bound rule. **control.py → normalized_wrench_error** also records separate predicted and realized wrench discrepancies against desired wrench. These metrics have distinct labels in the logs. Neither commanded bound is the realized platform-end tension or the cable pull rating.

Control updates every 20 ms and commands are held over the intervening 10 ms plant step. The flexible-controller input history is updated on the held step using that step's measured geometry. Training/probe identification behavior runs its catenary-compensated allocation with tension dither at the plant rate. Runtime metrics distinguish controller-only latency and total update latency including the observer. See **control.py → simulate_closed_loop**, **identify.py → generate_identification_rollout**, and config fields controller_divisor, controller_dt, qp_lambda_ref, qp_lambda_smooth.

## Draft reconciliation

The supplied workspace had the protocol and archived implementation, with no identifiable manuscript draft for a line-by-line comparison. Check any later draft against the 100 Hz history, target definition, normalized QP residual, fixed/cross-split DOB difference, and distinct command and realized tensions documented here.

