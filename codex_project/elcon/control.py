"""Five frozen controllers on the matched L2 plant (final notebook cells 21–22)."""

import time
from collections import deque

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from .config import CFG
from .identify import cable_features
from .physics import (COM_NOM, EA_NOM, G, I_COM_NOM, M_NOM, MU_NOM, TMIN, TMAX, TREF,
                      advance_modes_exact, allocate_tensions, cable_geometry, catenary_forces,
                      command_to_rest_length, desired_wrench, dynamic_cable_forces, inertia_world,
                      integrate_rigid_state, orientation_error_world, rigid_forward_about_O, wrench_from_forces)
from .reference import add_chirp_micro_excitation, add_fixed_micro_excitation, make_trajectory

# ============================================================
# 15A. Inference, final scenarios, slow-fast filters, and safety helpers
# ============================================================
def pad_history(hist,current,history):
    arr=list(hist)+[current]
    if len(arr)<history: arr=[arr[0]]*(history-len(arr))+arr
    return np.stack(arr[-history:])

def normalized_wrench_error(hpred,hdes,mass_scale=M_NOM):
    Fs=mass_scale*G; S=np.diag([1/Fs]*3+[1/(Fs*1.0)]*3); return float(np.linalg.norm(S@(np.asarray(hpred)-np.asarray(hdes))))

def bounded_compensation(h,mass_scale=M_NOM):
    h=np.asarray(h,float).copy(); Fs=mass_scale*G; S=np.diag([1/Fs]*3+[1/(Fs*1.0)]*3); n=float(np.linalg.norm(S@h)); cap=float(CFG['compensation_normalized_cap'])
    return (h*(cap/n),1) if n>cap and n>0 else (h,0)

def measured_state(true,noise_rng,noise=False):
    p=true['p'].copy(); Rm=true['R'].copy(); v=true['v'].copy(); om=true['omega'].copy()
    if noise:
        p+=noise_rng.normal(0,CFG['pos_noise_std_m'],3); v+=noise_rng.normal(0,CFG['vel_noise_std_mps'],3); om+=noise_rng.normal(0,CFG['omega_noise_std_rps'],3)
        dr=noise_rng.normal(0,np.deg2rad(CFG['ori_noise_std_deg']),3); Rm=Rotation.from_rotvec(dr).as_matrix()@Rm
    return dict(p=p,R=Rm,v=v,omega=om)

def hidden_cable_params(seed,scenario):
    rng=np.random.default_rng(seed)
    if scenario=='slow_uncertainty':
        return dict(ea_scale=rng.choice([rng.uniform(.92,.96),rng.uniform(1.04,1.08)]),mu_scale=rng.choice([rng.uniform(.96,.98),rng.uniform(1.02,1.04)]),zeta=rng.uniform(.008,.020))
    return dict(ea_scale=rng.uniform(.98,1.02),mu_scale=rng.uniform(.99,1.01),zeta=rng.uniform(.008,.022))

def external_wrench(t,scenario,seed):
    if scenario!='mixed_disturbance': return np.zeros(6)
    ph=(seed%17)*.13; step=1.0 if 2.5<t<4.5 else 0.0
    F=np.array([55*step+25*np.sin(2*np.pi*.55*t+ph),-35*step+20*np.sin(2*np.pi*.40*t+.4),22*step])
    M=np.array([5*np.sin(2*np.pi*.65*t),-3.5*step,4*np.sin(2*np.pi*.50*t+.2)])
    return np.r_[F,M]

def scenario_reference(seed,scenario,N):
    if scenario=='nominal':
        r=make_trajectory(seed,N,CFG['dt'],'multisine','interior',.85,14,False); r['excitation_frequency']=np.zeros(N); return r
    if scenario=='slow_uncertainty':
        r=make_trajectory(seed,N,CFG['dt'],'ellipse','intermediate',.80,15,False); r['excitation_frequency']=np.zeros(N); return r
    if scenario=='transition_chirp':
        r=make_trajectory(seed,N,CFG['dt'],'ellipse','intermediate',.70,14,False); return add_chirp_micro_excitation(r,seed+91,CFG['dt'],.6,4.2,(0.0055,0.0045,0.0038))
    if scenario=='fast_dynamics':
        r=make_trajectory(seed,N,CFG['dt'],'figure8','intermediate',.72,14,False); return add_fixed_micro_excitation(r,seed+93,CFG['dt'],(3.4,4.1),(0.0065,0.0055,0.0045))
    if scenario=='mixed_disturbance':
        r=make_trajectory(seed,N,CFG['dt'],'multisine','intermediate',.75,16,False); return add_fixed_micro_excitation(r,seed+95,CFG['dt'],(3.1,3.9),(0.0055,0.0045,0.0038))
    if scenario=='boundary_constraints':
        r=make_trajectory(seed,N,CFG['dt'],'figure8','boundary',.85,16,False); r['excitation_frequency']=np.zeros(N); return r
    raise KeyError(scenario)

def scenario_bounds(scenario): return (TMIN,CFG['stress_Tmax_N']) if scenario=='boundary_constraints' else (TMIN,TMAX)

def scenario_excitation_frequency(ref,k):
    a=ref.get('excitation_frequency',None)
    return float(a[k]) if a is not None and len(a)>k else 0.0

class EpisodeTerminated(RuntimeError):
    def __init__(self,reason,detail=''): super().__init__(reason); self.reason=str(reason); self.detail=str(detail)

def control_safety_status(state,geo):
    vals=[state.get('p'),state.get('v'),state.get('omega'),state.get('R'),state.get('q'),state.get('qd')]
    if any(v is not None and not np.isfinite(np.asarray(v)).all() for v in vals): return False,'nonfinite_state'
    p=np.asarray(state['p']); v=np.asarray(state['v']); om=np.asarray(state['omega'])
    if abs(p[0])>CFG['control_x_abs_max_m'] or abs(p[1])>CFG['control_y_abs_max_m'] or not (CFG['control_z_min_m']<=p[2]<=CFG['control_z_max_m']): return False,'workspace_exit'
    if np.linalg.norm(v)>CFG['control_speed_max_mps']: return False,'speed_limit'
    if np.linalg.norm(om)>CFG['control_omega_max_rps']: return False,'angular_speed_limit'
    if np.max(geo['L'])>CFG['control_cable_length_max_m']: return False,'cable_length_limit'
    c=float(np.linalg.cond(geo['W']))
    if not np.isfinite(c) or c>CFG['control_cond_hard_limit']: return False,'wrench_condition_limit'
    return True,''

DOB_METHODS={'dob_qp','always_on_hybrid_qp','slow_fast_composite_qp'}
FLEX_METHODS={'residual_qp','always_on_hybrid_qp','slow_fast_composite_qp'}
# ============================================================
# 15B. Multi-rate closed-loop simulator (100-Hz plant, 50-Hz controller)
# ============================================================
MAIN_METHODS=['catenary_qp','dob_qp','residual_qp','always_on_hybrid_qp','slow_fast_composite_qp']
MAIN_SCENARIOS=['nominal','slow_uncertainty','transition_chirp','fast_dynamics','mixed_disturbance','boundary_constraints']
PRIMARY_DYNAMIC_SCENARIOS=['transition_chirp','fast_dynamics','mixed_disturbance']

ORACLE_METHOD = "diagnostic_true_dynamic_qp"


def oracle_residual(geo, tension, q, parameters):
    """Same-state L2 minus L1 at the candidate command, with matched true material."""
    rest = command_to_rest_length(geo, tension)
    dynamic, static, _, diag = dynamic_cable_forces(
        geo, rest, q, EA_NOM*parameters["ea_scale"], MU_NOM*parameters["mu_scale"])
    if not diag["success"]:
        raise EpisodeTerminated("oracle_catenary_failure", f'{diag["max_resid"]:.3e} m')
    return wrench_from_forces(geo["r"], dynamic-static)


def simulate_closed_loop(method,scenario,seed,model_seed=None,dob_cutoff_hz=2.0,composite_cutoff_hz=2.0,control_seconds=None,warmup_seconds=None,*,infer=None,raw=None,diagnostic=False):
    is_oracle = method == ORACLE_METHOD and diagnostic
    if method not in MAIN_METHODS and not is_oracle:
        raise ValueError(f'Unknown controller: {method}')
    if method in FLEX_METHODS and infer is None:
        raise ValueError('A loaded GRU predictor is required for this controller')
    history=CFG['history']
    dt=CFG['dt']; ctrl_div=CFG['controller_divisor']; ctrl_dt=CFG['controller_dt']
    csec=CFG['control_seconds'] if control_seconds is None else float(control_seconds); wsec=CFG['warmup_seconds'] if warmup_seconds is None else float(warmup_seconds)
    nmain=int(round(csec/dt)); nwarm=int(round(wsec/dt)); N=nwarm+nmain+1
    refmove=scenario_reference(seed+31,scenario,nmain+1)
    def prepend(arr): return np.concatenate([np.repeat(arr[[0]],nwarm,axis=0),arr],axis=0)
    ref={k:prepend(refmove[k]) for k in ['p','v','a','R','omega','alpha']}; ref['t']=np.arange(N)*dt
    if 'excitation_frequency' in refmove: ref['excitation_frequency']=np.concatenate([np.repeat(refmove['excitation_frequency'][[0]],nwarm),refmove['excitation_frequency']])
    truepars=hidden_cable_params(seed+77,scenario); tmin,tmax=scenario_bounds(scenario)
    if model_seed is None: model_seed=CFG['model_seeds'][0]
    state=dict(p=ref['p'][0].copy(),R=ref['R'][0].copy(),v=np.zeros(3),omega=np.zeros(3))
    geo=cable_geometry(state['p'],state['R']); state['q']=np.zeros((8,CFG['n_modes_ref'],3),dtype=float); state['qd']=np.zeros_like(state['q'])
    Tprev=np.full(8,TREF); state['L0']=command_to_rest_length(geo,Tprev)
    hist=deque(maxlen=history-1); noise_rng=np.random.default_rng(seed+999);
    # Common plant-rate measurements plus a common post-update DOB measurement stream.
    dob_noise_rng=np.random.default_rng(np.random.SeedSequence([seed, 0xD0B])); delay_queue=deque(maxlen=2); dhat=np.zeros(6); prev_meas_ctrl=None; logs=[]
    beta_dob=1-np.exp(-2*np.pi*float(dob_cutoff_hz)*ctrl_dt); alpha_sf=1-np.exp(-2*np.pi*float(composite_cutoff_hz)*ctrl_dt); flex_lp=np.zeros(6)
    guess_ctrl=None; guess_true=None; guess_dob=None; guess_log=None; guess_hold=None
    last_T=Tprev.copy(); last_qp=dict(normalized_wrench_residual=np.nan,active_fraction=np.nan); last_residual=np.zeros(6); last_controller_us=np.nan
    last_hdes=np.zeros(6)
    last_Fnom=None; last_slow=np.zeros(6); last_fast=np.zeros(6); last_rawflex=np.zeros(6); last_comp_saturated=0; terminated=False; termination_reason=''

    termination_detail=''; termination_step=-1
    qp_attempts = qp_failures = 0
    def allocate(*args):
        nonlocal qp_attempts, qp_failures
        tension, diag = allocate_tensions(*args)
        qp_attempts += 1
        qp_failures += int(not diag["success"])
        return tension, diag
    for k in range(N-1):
        try:
            hold_us=np.nan
            inference_times = []
            allocation_status = []
            oracle_value = None
            if not all(np.isfinite(state[key]).all() for key in ('p','v','R','omega','q','qd')):
                raise EpisodeTerminated('nonfinite_state','pre-control')
            geo_pre=cable_geometry(state['p'],state['R'],state['v'],state['omega']); ok,reason=control_safety_status(state,geo_pre)
            if not ok: raise EpisodeTerminated(reason,'pre-control safety envelope')
            noise=(scenario=='mixed_disturbance'); meas_now=measured_state(state,noise_rng,noise=noise); delay_queue.append(meas_now)
            meas=delay_queue[0] if (noise and len(delay_queue)==2) else meas_now; update=(k%ctrl_div==0)
            if update:
                ct0=time.perf_counter(); refk={key:ref[key][k] for key in ['p','v','a','R','omega','alpha']}; hdes=desired_wrench(meas['p'],meas['R'],meas['v'],meas['omega'],refk)
                geo_m=cable_geometry(meas['p'],meas['R'],meas['v'],meas['omega']); T,qpdiag=allocate(geo_m['W'],hdes,Tprev,tmin,tmax)
                allocation_status.append(qpdiag['status'])
                if not qpdiag['success']: raise EpisodeTerminated('qp_failure',f'initial allocation; status={qpdiag["status"]}')
                residual_hat=np.zeros(6); Fn=None; current_feat=None; raw_flex=np.zeros(6); slow_part=np.zeros(6); fast_part=np.zeros(6)
                ncomp=CFG['catenary_compensation_iterations'] if method=='catenary_qp' else CFG['learned_compensation_iterations']
                for _ in range(ncomp):
                    L0pred=command_to_rest_length(geo_m,T); Fn,cd=catenary_forces(geo_m,L0pred,EA_NOM,MU_NOM,guesses=guess_ctrl); guess_ctrl=cd['guesses']
                    if not cd['success']: raise EpisodeTerminated('controller_catenary_failure',f'max_resid={cd["max_resid"]:.3e}')
                    dcat=wrench_from_forces(geo_m['r'],Fn)-geo_m['W']@T
                    current_feat,_basis=cable_features(geo_m,T,L0pred,Fn); seq=pad_history(hist,current_feat,history)
                    if method in FLEX_METHODS:
                        started = time.perf_counter()
                        raw_flex = infer(seq,model_seed)
                        inference_times.append(1e6*(time.perf_counter()-started))
                    if method=='catenary_qp': residual_hat=np.zeros(6); slow_part=np.zeros(6); fast_part=np.zeros(6)
                    elif method=='dob_qp': residual_hat=dhat.copy(); slow_part=dhat.copy(); fast_part=np.zeros(6)
                    elif method=='residual_qp': residual_hat=raw_flex.copy(); slow_part=np.zeros(6); fast_part=raw_flex.copy()
                    elif method=='always_on_hybrid_qp': residual_hat=dhat+raw_flex; slow_part=dhat.copy(); fast_part=raw_flex.copy()
                    elif method=='slow_fast_composite_qp':
                        # One-step complementary high-pass prediction without committing filter state inside QP iterations.
                        lp_trial=flex_lp+alpha_sf*(raw_flex-flex_lp); fast_trial=raw_flex-lp_trial
                        residual_hat=dhat+fast_trial; slow_part=dhat.copy(); fast_part=fast_trial.copy()
                    elif is_oracle:
                        residual_hat = oracle_residual(geo_pre, T, state["q"], truepars)
                    residual_hat,_sat_iter=bounded_compensation(residual_hat)
                    Tnew,qpdiag=allocate(geo_m['W'],hdes-dcat-residual_hat,Tprev,tmin,tmax)
                    allocation_status.append(qpdiag['status'])
                    if not qpdiag['success']: raise EpisodeTerminated('qp_failure',f'compensated allocation; status={qpdiag["status"]}')
                    if np.max(np.abs(Tnew-T))<0.25: T=Tnew; break
                    T=Tnew
                # Accept final catenary/feature state and commit fast-filter state exactly once per controller sample.
                L0pred=command_to_rest_length(geo_m,T); Fn,cdacc=catenary_forces(geo_m,L0pred,EA_NOM,MU_NOM,guesses=guess_ctrl); guess_ctrl=cdacc['guesses']
                if not cdacc['success']: raise EpisodeTerminated('controller_catenary_failure',f'accepted max_resid={cdacc["max_resid"]:.3e}')
                current_feat,_basis=cable_features(geo_m,T,L0pred,Fn); seq=pad_history(hist,current_feat,history)
                if method in FLEX_METHODS:
                    started = time.perf_counter()
                    raw_flex=infer(seq,model_seed)
                    inference_times.append(1e6*(time.perf_counter()-started))
                    if method=='residual_qp': residual_hat=raw_flex.copy(); slow_part=np.zeros(6); fast_part=raw_flex.copy()
                    elif method=='always_on_hybrid_qp': residual_hat=dhat+raw_flex; slow_part=dhat.copy(); fast_part=raw_flex.copy()
                    elif method=='slow_fast_composite_qp':
                        flex_lp=flex_lp+alpha_sf*(raw_flex-flex_lp); fast_part=raw_flex-flex_lp; slow_part=dhat.copy(); residual_hat=slow_part+fast_part
                elif method=='dob_qp': residual_hat=dhat.copy(); slow_part=dhat.copy(); fast_part=np.zeros(6)
                elif is_oracle:
                    oracle_value = oracle_residual(geo_pre, T, state["q"], truepars)
                    residual_hat = fast_part = oracle_value
                else: residual_hat=np.zeros(6); slow_part=np.zeros(6); fast_part=np.zeros(6)
                residual_hat,comp_saturated=bounded_compensation(residual_hat)
                hpred=wrench_from_forces(geo_m['r'],Fn)+residual_hat; pred_slack=normalized_wrench_error(hpred,hdes,M_NOM); controller_us=1e6*(time.perf_counter()-ct0)
                last_hdes=hdes.copy()
                last_T=T.copy(); last_qp=qpdiag; last_residual=residual_hat.copy(); last_controller_us=controller_us; last_Fnom=Fn; last_slow=slow_part.copy(); last_fast=fast_part.copy(); last_rawflex=raw_flex.copy(); last_comp_saturated=int(comp_saturated)
                if method in FLEX_METHODS: hist.append(current_feat)
                Tprev=T
            else:
                T=last_T.copy(); qpdiag=last_qp; residual_hat=last_residual.copy(); pred_slack=np.nan; controller_us=np.nan; Fn=last_Fnom; slow_part=last_slow.copy(); fast_part=last_fast.copy(); raw_flex=last_rawflex.copy(); comp_saturated=last_comp_saturated

                if method in FLEX_METHODS:
                    held_start=time.perf_counter()
                    geo_m=cable_geometry(meas['p'],meas['R'],meas['v'],meas['omega'])
                    rest_m=command_to_rest_length(geo_m,T)
                    held_nom, held_diag=catenary_forces(geo_m,rest_m,guesses=guess_hold)
                    guess_hold=held_diag['guesses']
                    if not held_diag['success']:
                        raise EpisodeTerminated('controller_catenary_failure','held-command history')
                    current_feat,_=cable_features(geo_m,T,rest_m,held_nom)
                    hist.append(current_feat)
                    hold_us=1e6*(time.perf_counter()-held_start)

            if method in FLEX_METHODS and not np.isfinite(current_feat).all():
                raise EpisodeTerminated('nonfinite_feature')
            if not np.isfinite(T).all() or (T<tmin-1e-8).any() or (T>tmax+1e-8).any():
                raise EpisodeTerminated('invalid_command')
            geo_t=cable_geometry(state['p'],state['R'],state['v'],state['omega']); state['L0']=command_to_rest_length(geo_t,T)
            Ftrue,Fstat,slope,tdiag=dynamic_cable_forces(geo_t,state['L0'],state['q'],EA_NOM*truepars['ea_scale'],MU_NOM*truepars['mu_scale'],guesses=guess_true); guess_true=tdiag['guesses']
            if not tdiag['success']: raise EpisodeTerminated('true_catenary_failure',f'max_resid={tdiag["max_resid"]:.3e}')
            if not all(np.isfinite(a).all() for a in (Ftrue,Fstat,slope)):
                raise EpisodeTerminated('nonfinite_force')
            htrue=wrench_from_forces(geo_t['r'],Ftrue); hext=external_wrench(ref['t'][k],scenario,seed); acc,alpha=rigid_forward_about_O(state['R'],state['omega'],htrue,M_NOM,I_COM_NOM,COM_NOM,hext)
            if not (np.isfinite(acc).all() and np.isfinite(alpha).all()): raise EpisodeTerminated('nonfinite_acceleration')
            dynamic_label=wrench_from_forces(geo_t['r'],Ftrue-Fstat)
            true_dyn_force=float(np.linalg.norm(dynamic_label[:3])) if update else np.nan
            endpoint_actual=np.linalg.norm(Ftrue,axis=1)
            endpoint_excursions = (endpoint_actual < tmin) | (endpoint_actual > tmax)
            if raw is not None:
                Fn_true, nominal_log=catenary_forces(geo_t,state['L0'],guesses=guess_log)
                guess_log=nominal_log['guesses']
                if not nominal_log['success']:
                    raise EpisodeTerminated('nominal_log_catenary_failure')
                parameter_label=wrench_from_forces(geo_t['r'],Fstat-Fn_true)
                raw.append(dict(step=k-nwarm, time_s=(k-nwarm)*dt, controller_update=update,
                    p=state['p'], R=state['R'], v=state['v'], omega=state['omega'],
                    q=state['q'].copy(), qd=state['qd'].copy(), a=acc, alpha=alpha,
                    p_measured=meas['p'], R_measured=meas['R'], v_measured=meas['v'], omega_measured=meas['omega'],
                    p_ref=ref['p'][k], R_ref=ref['R'][k], v_ref=ref['v'][k], a_ref=ref['a'][k],
                    omega_ref=ref['omega'][k], alpha_ref=ref['alpha'][k],
                    T_command=T, L0=state['L0'], lengths=geo_t['L'],
                    F_nom=Fn_true,F_static=Fstat,F_dynamic=Ftrue,F_endpoint_tension=endpoint_actual,
                    T_static_min_along=tdiag['T_min_along'], T_static_max_along=tdiag['T_max_along'],
                    cat_residual_m=tdiag['residuals'], nominal_cat_residual_m=nominal_log['residuals'],
                    true_dynamic=dynamic_label, true_parameter=parameter_label,
                    true_total=dynamic_label+parameter_label, external_wrench=hext,
                    raw_gru=raw_flex, dob_component=slow_part, fast_component=fast_part,
                    bounded_compensation=residual_hat, modal_slope=slope,
                    f1_Hz=np.sqrt(np.maximum(np.linalg.norm(Fstat,axis=1),50.0)/(MU_NOM*truepars['mu_scale']))/(2*geo_t['L']),
                    qp_active_fraction=qpdiag['active_fraction'], qp_slack_norm=qpdiag['normalized_wrench_residual'],
                    compensation_saturated=comp_saturated, wrench_condition=np.linalg.cond(geo_t['W']),
                    controller_time_us=controller_us, predicted_closedloop_slack=pred_slack,
                    held_history_time_us=hold_us, desired_wrench=last_hdes, achieved_cable_wrench=htrue,
                    l2_endpoint_outside_command_envelope=endpoint_excursions,
                    qp_status=qpdiag["status"] if update else np.nan,
                    gru_inference_total_us=sum(inference_times) if inference_times else np.nan))
                if is_oracle and update:
                    raw[-1]["oracle_uncapped"] = oracle_value
                if method in FLEX_METHODS:
                    raw[-1]['model_feature']=current_feat

            state['q'],state['qd']=advance_modes_exact(state['q'],state['qd'],geo_t,Fstat,acc,alpha,state['omega'],MU_NOM*truepars['mu_scale'],truepars['zeta'],dt)
            state=integrate_rigid_state(state,acc,alpha,dt)
            if not all(np.isfinite(state[key]).all() for key in ('p','v','R','omega','q','qd')):
                raise EpisodeTerminated('nonfinite_state','post-integration')
            geo_next=cable_geometry(state['p'],state['R'],state['v'],state['omega']); ok,reason=control_safety_status(state,geo_next)
            if not ok: raise EpisodeTerminated(reason,'post-integration safety envelope')
            if raw is not None:
                raw[-1].update(p_next=state['p'], R_next=state['R'], v_next=state['v'], omega_next=state['omega'])
            evec=ref['p'][k+1]-state['p']; poserr=float(np.linalg.norm(evec)); orierr=float(np.linalg.norm(orientation_error_world(ref['R'][k+1],state['R'])))
            if k>=nwarm:
                logs.append(dict(method=method,scenario=scenario,trial=seed,model_seed=int(model_seed) if method in FLEX_METHODS else -1,
                    step=k-nwarm,time_s=(k-nwarm+1)*dt,controller_update=int(update),pos_error=poserr,ex=evec[0],ey=evec[1],ez=evec[2],ori_error_rad=orierr,
                    speed=float(np.linalg.norm(state['v'])),desired_speed=float(np.linalg.norm(ref['v'][k+1])),excitation_frequency_Hz=scenario_excitation_frequency(ref,k+1),
                    px=state['p'][0],py=state['p'][1],pz=state['p'][2],pdx=ref['p'][k+1,0],pdy=ref['p'][k+1,1],pdz=ref['p'][k+1,2],
                    cmd_tmin=T.min(),cmd_tmax=T.max(),actual_tmin=float(np.min(tdiag['T_min_along'])),actual_tmax=float(np.max(tdiag['T_max_along'])),
                    l2_endpoint_tmin=float(endpoint_actual.min()),l2_endpoint_tmax=float(endpoint_actual.max()),
                    l2_endpoint_outside_command_envelope_fraction=float(endpoint_excursions.mean()),
                    l2_endpoint_above_rating_fraction=float((endpoint_actual > CFG["Tmax_hardware_N"]).mean()),
                    actual_wrench_error_norm=normalized_wrench_error(htrue,last_hdes),
                    qp_status=qpdiag["status"] if update else np.nan,
                    qp_solves=len(allocation_status), gru_inference_calls=len(inference_times),
                    gru_inference_total_us=sum(inference_times) if inference_times else np.nan,
                    gru_inference_max_us=max(inference_times,default=np.nan),
                    qp_slack_norm=float(qpdiag['normalized_wrench_residual']) if update else np.nan,predicted_closedloop_slack=float(pred_slack) if update else np.nan,qp_active_fraction=float(qpdiag['active_fraction']) if update else np.nan,
                    slow_comp_force_norm=float(np.linalg.norm(slow_part[:3])),fast_comp_force_norm=float(np.linalg.norm(fast_part[:3])),raw_flex_force_norm=float(np.linalg.norm(raw_flex[:3])),total_comp_force_norm=float(np.linalg.norm(residual_hat[:3])),true_dynamic_force_norm=true_dyn_force,compensation_saturated=int(comp_saturated),
                    modal_slope_max=float(np.max(np.linalg.norm(slope,axis=1))),wrench_cond=float(np.linalg.cond(geo_t['W'])),controller_time_us=controller_us,true_catenary_max_residual_m=float(tdiag['max_resid']),terminated_early=0,termination_reason='',
                    **{f'T{i+1}':T[i] for i in range(8)}))

            if update and method in DOB_METHODS:
                observer_start=time.perf_counter()
                next_meas=measured_state(state,dob_noise_rng,noise=noise)
                if prev_meas_ctrl is not None:
                    ae=(next_meas['v']-prev_meas_ctrl['v'])/ctrl_dt; al=(next_meas['omega']-prev_meas_ctrl['omega'])/ctrl_dt
                    cN=next_meas['R']@COM_NOM; Iwn=inertia_world(next_meas['R'],I_COM_NOM); aC=ae+np.cross(al,cN)+np.cross(next_meas['omega'],np.cross(next_meas['omega'],cN)); Fc=M_NOM*(aC-np.array([0.,0.,-G])); hreq=np.r_[Fc,Iwn@al+np.cross(next_meas['omega'],Iwn@next_meas['omega'])+np.cross(cN,Fc)]
                    ge=cable_geometry(next_meas['p'],next_meas['R'],next_meas['v'],next_meas['omega']); Fcn,cddob=catenary_forces(ge,command_to_rest_length(ge,T),EA_NOM,MU_NOM,guesses=guess_dob); guess_dob=cddob['guesses']
                    if not cddob['success']:
                        raise EpisodeTerminated('dob_catenary_failure',f'max_resid={cddob["max_resid"]:.3e}')
                    dhat=dhat+beta_dob*((hreq-wrench_from_forces(ge['r'],Fcn))-dhat)
                prev_meas_ctrl=next_meas
                observer_us=1e6*(time.perf_counter()-observer_start)
                if raw is not None:
                    raw[-1].update(dob_time_us=observer_us, dob_after_update=dhat.copy(),
                                   dob_measured_v=next_meas['v'], dob_measured_omega=next_meas['omega'],
                                   dob_measured_p=next_meas['p'], dob_measured_R=next_meas['R'])
                if k>=nwarm:
                    logs[-1]['dob_time_us']=observer_us
            if update and k>=nwarm:
                logs[-1]['total_update_time_us']=controller_us+logs[-1].get('dob_time_us',0.)
            if k>=nwarm:
                logs[-1]['held_history_time_us']=hold_us
        except EpisodeTerminated as exc:
            terminated=True; termination_reason=exc.reason; termination_detail=exc.detail; termination_step=k-nwarm; break

    completed=(not terminated) and (len(logs)>=nmain); completion_fraction=min(1.0,len(logs)/max(nmain,1))
    if not logs:
        logs=[dict(method=method,scenario=scenario,trial=seed,model_seed=int(model_seed) if method in FLEX_METHODS else -1,step=-1,time_s=0.0,controller_update=0,pos_error=CFG['failure_penalty_position_m'],ex=np.nan,ey=np.nan,ez=np.nan,ori_error_rad=np.nan,speed=np.nan,desired_speed=np.nan,excitation_frequency_Hz=np.nan,
                   px=np.nan,py=np.nan,pz=np.nan,pdx=np.nan,pdy=np.nan,pdz=np.nan,cmd_tmin=np.nan,cmd_tmax=np.nan,actual_tmin=np.nan,actual_tmax=np.nan,qp_slack_norm=np.nan,predicted_closedloop_slack=np.nan,qp_active_fraction=np.nan,
                   slow_comp_force_norm=np.nan,fast_comp_force_norm=np.nan,raw_flex_force_norm=np.nan,total_comp_force_norm=np.nan,true_dynamic_force_norm=np.nan,compensation_saturated=np.nan,modal_slope_max=np.nan,wrench_cond=np.nan,controller_time_us=np.nan,true_catenary_max_residual_m=np.nan,terminated_early=1,termination_reason=termination_reason,
                   **{f'T{i+1}':np.nan for i in range(8)})]
    df=pd.DataFrame(logs); df['episode_completed']=int(completed); df['completion_fraction']=completion_fraction
    if terminated: df.loc[df.index[-1],'terminated_early']=1; df.loc[df.index[-1],'termination_reason']=termination_reason
    df['termination_detail']=termination_detail
    df['termination_step']=termination_step
    df['qp_attempts_episode']=qp_attempts
    df['qp_failures_episode']=qp_failures
    for key,value in truepars.items():
        df[key]=value
    return df
