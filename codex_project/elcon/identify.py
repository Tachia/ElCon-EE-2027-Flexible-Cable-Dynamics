"""Causal identification rollouts (final notebook cell 13)."""

import math

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from .config import CFG, MASTER_SEED
from .physics import (COM_NOM, EA_NOM, I_COM_NOM, M_NOM, MU_NOM, TMIN, TMAX, TREF,
                      advance_modes_exact, allocate_tensions, cable_geometry, catenary_forces,
                      command_to_rest_length, desired_wrench, integrate_rigid_state, modal_force_correction,
                      orientation_error_world, ortho_basis, random_modal_state, rigid_forward_about_O, wrench_from_forces)
from .reference import make_braking_trajectory, make_trajectory

# ============================================================
# 8. Identification dataset: hidden-parameter dynamic cable trajectories
# ============================================================
FEATURE_NAMES=['L','dL','ux','uy','uz','rx','ry','rz','Bv_axial','Bv_t1','Bv_t2','Tcmd','L0','Fcat_axial','Fcat_t1','Fcat_t2']
NF=len(FEATURE_NAMES)

class RolloutRejected(RuntimeError):
    """A deterministic data-quality rejection, not a numerical crash.

    Identification trajectories are intentionally constrained to the validated operating envelope of
    the reduced L2 model.  Rejected candidate seeds are logged and replaced deterministically; they
    are never silently truncated or retained as corrupted samples.
    """
    def __init__(self, reason, step=-1, metrics=None):
        super().__init__(reason); self.reason=str(reason); self.step=int(step); self.metrics=metrics or {}

def draw_hidden_params(rng,mode='iid'):
    if mode=='ood_param':
        ea=rng.choice([rng.uniform(.84,.90),rng.uniform(1.10,1.16)])
        mu=rng.choice([rng.uniform(.90,.94),rng.uniform(1.06,1.10)])
        zeta=rng.choice([rng.uniform(.002,.005),rng.uniform(.030,.040)])
    else:
        ea=rng.uniform(.95,1.05); mu=rng.uniform(.97,1.03); zeta=rng.uniform(.006,.025)
    return dict(ea_scale=float(ea),mu_scale=float(mu),zeta=float(zeta))

def catenary_compensated_command(geo,hdes,Tprev,tmin=TMIN,tmax=TMAX,n_iter=1,guess=None):
    T,qd=allocate_tensions(geo['W'],hdes,Tprev,tmin,tmax)
    if not qd['success']: raise RuntimeError('Tension allocation failed')
    g=guess
    for _ in range(n_iter):
        L0=command_to_rest_length(geo,T); Fn,cd=catenary_forces(geo,L0,EA_NOM,MU_NOM,guesses=g); g=cd['guesses']
        if not cd['success']: raise RuntimeError('Nominal catenary solve failed')
        dcat=wrench_from_forces(geo['r'],Fn)-geo['W']@T
        T,qd=allocate_tensions(geo['W'],hdes-dcat,Tprev,tmin,tmax)
        if not qd['success']: raise RuntimeError('Tension allocation failed')
    return T,g,qd

def cable_features(geo,Tcmd,L0,Fnom):
    e1,e2=ortho_basis(geo['u']); basis=np.stack([geo['u'],e1,e2],axis=1)
    Bvloc=np.einsum('ibj,ij->ib',basis,geo['Bv']); Floc=np.einsum('ibj,ij->ib',basis,Fnom)
    feat=np.concatenate([geo['L'][:,None],geo['dL'][:,None],geo['u'],geo['r'],Bvloc,Tcmd[:,None],L0[:,None],Floc],axis=1)
    return feat,basis

def rollout_limits(region):
    if region=='boundary':
        return dict(cond=float(CFG['boundary_cond_limit']),poserr=float(CFG['boundary_max_position_error_m']))
    return dict(cond=float(CFG['identification_cond_limit']),poserr=float(CFG['identification_max_position_error_m']))

def _reject_if_invalid(split,seed,k,state,ref_next,geo_next,slope,tdiag):
    lim=rollout_limits(ref_next['region'])
    finite=(np.isfinite(state['p']).all() and np.isfinite(state['v']).all() and
            np.isfinite(state['omega']).all() and np.isfinite(state['R']).all() and
            np.isfinite(state['q']).all() and np.isfinite(state['qd']).all())
    if not finite:
        raise RolloutRejected('nonfinite_state',k)
    cond=float(np.linalg.cond(geo_next['W']))
    poserr=float(np.linalg.norm(ref_next['p']-state['p']))
    orierr=float(np.linalg.norm(orientation_error_world(ref_next['R'],state['R'])))
    maxslope=float(np.max(np.linalg.norm(slope,axis=1)))
    tmin_actual=float(np.min(tdiag['T_min_along'])); tmax_actual=float(np.max(tdiag['T_max_along']))
    metrics=dict(cond=cond,poserr_m=poserr,orierr_deg=np.rad2deg(orierr),max_slope=maxslope,
                 actual_tmin_N=tmin_actual,actual_tmax_N=tmax_actual)
    absrot=float(np.linalg.norm(Rotation.from_matrix(state['R']).as_rotvec()))
    speed=float(np.linalg.norm(state['v']))
    metrics.update(abs_rotation_deg=np.rad2deg(absrot),speed_mps=speed)
    # Identification validity is based on the actual robot state and the declared reduced-model
    # envelope, not on closeness to the behavior-policy reference. Tracking errors are retained
    # as audit variables because a system-identification rollout need not be a good tracking run.
    if cond>lim['cond']: raise RolloutRejected('wrench_matrix_condition',k,metrics)
    p=state['p']
    if abs(p[0])>CFG['identification_x_abs_max_m'] or abs(p[1])>CFG['identification_y_abs_max_m'] or not (CFG['identification_z_min_m']<=p[2]<=CFG['identification_z_max_m']):
        raise RolloutRejected('workspace_envelope',k,metrics)
    if speed>CFG['identification_speed_max_mps']: raise RolloutRejected('speed_envelope',k,metrics)
    if absrot>np.deg2rad(CFG['identification_abs_rotation_max_deg']): raise RolloutRejected('orientation_envelope',k,metrics)
    if maxslope>CFG['identification_max_modal_slope']: raise RolloutRejected('small_slope_limit',k,metrics)
    if tmin_actual<=1.0: raise RolloutRejected('near_slack_actual_cable',k,metrics)
    if tmax_actual>CFG['Tmax_hardware_N']: raise RolloutRejected('hardware_tension_limit',k,metrics)
    return metrics

def generate_identification_rollout(seed,split,steps,dt,family,region,freq_scale=1.0,param_mode='iid',excitation_band=None,initial_modal_amp=0.006):
    """Generate one causal, bounded L2 identification episode.

    The L2 platform and cable states evolve causally.  Hidden cable parameters affect the plant but
    are never model inputs.  Episodes are intentionally finite (6 s in PAPER mode): this is long
    enough to contain many cycles of the ~3--4 Hz first cable mode, while preventing accumulated
    behavior-policy drift from being mislabeled as useful system-identification data.
    """
    rng=np.random.default_rng(seed); hidden=draw_hidden_params(rng,param_mode)
    micro='ood' if split=='ood_freq' else True
    rot_cmd_deg=10 if split=='ood_freq' else 18
    if family=='braking':
        ref=make_braking_trajectory(seed+17,steps+1,dt)
    else:
        ref=make_trajectory(seed+17,steps+1,dt,family,region,freq_scale,rot_deg=rot_cmd_deg,id_excitation=micro,excitation_band=excitation_band)
    state=dict(p=ref['p'][0].copy(),R=ref['R'][0].copy(),v=ref['v'][0].copy(),omega=ref['omega'][0].copy())
    geo_init=cable_geometry(state['p'],state['R'],state['v'],state['omega'])
    if family=='braking':
        q=np.zeros((8,CFG['n_modes_ref'],3),dtype=float); qd=np.zeros_like(q)
    else:
        
        if initial_modal_amp<=0:
            q=np.zeros((8,CFG['n_modes_ref'],3),dtype=float); qd=np.zeros_like(q)
        else:
            q,qd=random_modal_state(rng,geo_init,CFG['n_modes_ref'],amp_m=float(initial_modal_amp))
    state['q']=q; state['qd']=qd
    Tprev=np.full(8,TREF); state['L0']=command_to_rest_length(geo_init,Tprev)
    guess_ctrl=None; guess_nom=None; guess_true=None
    raw=[]
    feats=[]; ylocal=[]; yw=[]; yw_total=[]; yw_param=[]; yw_dynamic=[]; bases=[]; rs=[]; slope_hist=[]; state_hist=[]
    cond_hist=[]; poserr_hist=[]; orierr_hist=[]; actual_tmin_hist=[]; actual_tmax_hist=[]
    for k in range(steps):
        geo=cable_geometry(state['p'],state['R'],state['v'],state['omega'])
        cond_now=float(np.linalg.cond(geo['W']))
        if not np.isfinite(cond_now): raise RolloutRejected('nonfinite_wrench_condition',k)
        if cond_now>rollout_limits(region)['cond']:
            raise RolloutRejected('wrench_matrix_condition',k,dict(cond=cond_now))
        refk={key:ref[key][k] for key in ['p','v','a','R','omega','alpha']}
        hdes=desired_wrench(state['p'],state['R'],state['v'],state['omega'],refk)
        try:
            T,guess_ctrl,allocation=catenary_compensated_command(geo,hdes,Tprev,TMIN,TMAX,n_iter=1,guess=guess_ctrl)
        except RuntimeError as e:
            raise RolloutRejected('behavior_controller_catenary',k,dict(message=str(e),cond=cond_now)) from e
        dither=15.0*np.sin(2*np.pi*(1.3+0.13*np.arange(8))*ref['t'][k]+0.37*np.arange(8))
        T=np.clip(T+dither,TMIN,TMAX)
        L0=command_to_rest_length(geo,T); state['L0']=L0
        Fnom,dn=catenary_forces(geo,L0,EA_NOM,MU_NOM,guesses=guess_nom if guess_nom is not None else guess_ctrl); guess_nom=dn['guesses']
        Fstat,dtg=catenary_forces(geo,L0,EA_NOM*hidden['ea_scale'],MU_NOM*hidden['mu_scale'],guesses=guess_true); guess_true=dtg['guesses']
        if (not dn['success']) or (not dtg['success']): raise RolloutRejected('catenary_solve',k,dict(nominal_resid=dn['max_resid'],true_resid=dtg['max_resid']))
        dFdyn,slope=modal_force_correction(geo,Fstat,state['q'],EA_NOM*hidden['ea_scale'],L0)
        dFparam=Fstat-Fnom; Ftrue=Fstat+dFdyn; dFtotal=dFparam+dFdyn
        # PRIMARY LEARNING TARGET: only the history-dependent modal/dynamic correction L2-L1(true).
        # The catenary model remains responsible for quasi-static sag/elasticity. Parameter mismatch
        # is retained only as an audit/robustness quantity and is never supplied as a target feature.
        feat,basis=cable_features(geo,T,L0,Fnom); target_local=np.einsum('ibj,ij->ib',basis,dFdyn)
        feats.append(feat.astype(np.float32)); ylocal.append(target_local.astype(np.float32))
        yw.append(wrench_from_forces(geo['r'],dFdyn).astype(np.float32))
        yw_total.append(wrench_from_forces(geo['r'],dFtotal).astype(np.float32))
        yw_param.append(wrench_from_forces(geo['r'],dFparam).astype(np.float32))
        yw_dynamic.append(wrench_from_forces(geo['r'],dFdyn).astype(np.float32))
        bases.append(basis.astype(np.float32)); rs.append(geo['r'].astype(np.float32)); slope_hist.append(float(np.max(np.linalg.norm(slope,axis=1))))
        state_hist.append(np.r_[state['p'],state['v'],state['omega'],Rotation.from_matrix(state['R']).as_rotvec()].astype(np.float32))
        if not all(np.isfinite(a).all() for a in (feat,Fnom,Fstat,Ftrue)):
            raise RolloutRejected('nonfinite_force_or_feature',k)
        raw.append(dict(time_s=ref['t'][k], q=state['q'].copy(), qd=state['qd'].copy(),
            p_ref=ref['p'][k], R_ref=ref['R'][k], v_ref=ref['v'][k], a_ref=ref['a'][k],
            omega_ref=ref['omega'][k], alpha_ref=ref['alpha'][k],
            F_nom=Fnom, F_static=Fstat, F_dynamic=Ftrue, slope=slope,
            f1_Hz=np.sqrt(np.maximum(np.linalg.norm(Fstat,axis=1),50.0)/(MU_NOM*hidden['mu_scale']))/(2*geo['L']),
            static_min_tension_N=dtg['T_min_along'], static_max_tension_N=dtg['T_max_along'],
            cat_true_residual_m=dtg['residuals'], cat_nom_residual_m=dn['residuals'],
            wrench_condition=cond_now, qp_normalized_slack=allocation['normalized_wrench_residual'],
            qp_active_fraction=allocation['active_fraction'],
            post_dither_wrench_error=np.linalg.norm(geo['W']@T-hdes)/(M_NOM*9.81)))
        htrue=wrench_from_forces(geo['r'],Ftrue)
        acc,alpha=rigid_forward_about_O(state['R'],state['omega'],htrue,M_NOM,I_COM_NOM,COM_NOM)
        if not (np.isfinite(acc).all() and np.isfinite(alpha).all()):
            raise RolloutRejected('nonfinite_acceleration',k)
        raw[-1].update(a=acc,alpha=alpha)
        state['q'],state['qd']=advance_modes_exact(state['q'],state['qd'],geo,Fstat,acc,alpha,state['omega'],MU_NOM*hidden['mu_scale'],hidden['zeta'],dt)
        state=integrate_rigid_state(state,acc,alpha,dt)
        if not all(np.isfinite(state[key]).all() for key in ('p','v','R','omega','q','qd')):
            raise RolloutRejected('nonfinite_state',k)
        geo_next=cable_geometry(state['p'],state['R'],state['v'],state['omega'])
        ref_next=dict(p=ref['p'][k+1],R=ref['R'][k+1],region=region)
        metrics=_reject_if_invalid(split,seed,k,state,ref_next,geo_next,slope,dtg)
        cond_hist.append(metrics['cond']); poserr_hist.append(metrics['poserr_m']); orierr_hist.append(metrics['orierr_deg'])
        actual_tmin_hist.append(metrics['actual_tmin_N']); actual_tmax_hist.append(metrics['actual_tmax_N'])
        Tprev=T
    hidden_arr=np.repeat(np.array([[hidden['ea_scale'],hidden['mu_scale'],hidden['zeta']]],dtype=np.float32),steps,axis=0)
    diag=dict(seed=int(seed),split=split,family=family,region=region,steps=int(steps),
              max_condition=float(max(cond_hist)),max_position_error_m=float(max(poserr_hist)),
              max_orientation_error_deg=float(max(orierr_hist)),max_modal_slope=float(max(slope_hist)),
              min_actual_tension_N=float(min(actual_tmin_hist)),max_actual_tension_N=float(max(actual_tmax_hist)),
              ea_scale=hidden['ea_scale'],mu_scale=hidden['mu_scale'],zeta=hidden['zeta'])
    raw_arrays={key:np.stack([row[key] for row in raw]) for key in raw[0]}
    return dict(raw=raw_arrays,features=np.stack(feats),ylocal=np.stack(ylocal),ywrench=np.stack(yw),ywrench_total=np.stack(yw_total),ywrench_param=np.stack(yw_param),ywrench_dynamic=np.stack(yw_dynamic),basis=np.stack(bases),r=np.stack(rs),slope_max=np.asarray(slope_hist,dtype=np.float32),state=np.stack(state_hist),hidden_params=hidden_arr,diagnostics=diag)

def split_spec():
    return [
        ('train',CFG['n_train_traj'],['multisine','ellipse'],'interior',1.0,'iid'),
        ('val',CFG['n_val_traj'],['multisine','ellipse'],'intermediate',1.0,'iid'),
        ('gate_val',CFG['n_gate_val_traj'],['multisine','braking'],'intermediate',1.0,'iid'),
        ('test_iid',CFG['n_test_iid_traj'],['multisine','ellipse'],'intermediate',1.0,'iid'),
        ('transient',CFG['n_transient_traj'],['braking'],'intermediate',1.0,'iid'),
        ('ood_freq',CFG['n_ood_freq_traj'],['chirp'],'intermediate',2.0,'iid'),
        ('ood_param',CFG['n_ood_param_traj'],['multisine'],'intermediate',1.0,'ood_param'),
    ]

def generate_all_data(root, save_episode):
    steps=int(round(CFG['rollout_seconds']/CFG['dt'])); bundles={}; summary=[]; audit=[]
    seedbase=MASTER_SEED+1000
    for split_index,(split,n,fams,region,fs,pm) in enumerate(split_spec()):
        rollouts=[]; accepted=0; attempts=0; max_attempts=max(n+8,int(math.ceil(n*CFG['rollout_attempt_factor'])))
        # Non-overlapping deterministic seed block per split; rejection/resampling cannot leak trajectories across partitions.
        block_seed=seedbase+split_index*100000
        while accepted<n and attempts<max_attempts:
            seed=block_seed+attempts; fam=fams[accepted%len(fams)]
            try:
                r=generate_identification_rollout(seed,split,steps,CFG['dt'],fam,region,fs,pm)
                save_episode(root/'data'/'identification'/split/f'{seed}.npz',
                             **r.pop('raw'), **{k:v for k,v in r.items() if isinstance(v,np.ndarray)})
                rollouts.append(r); accepted+=1
                row=dict(r['diagnostics']); row.update(candidate_seed=seed,status='accepted',reason='',step=-1); audit.append(row)
            except RolloutRejected as e:
                row=dict(split=split,candidate_seed=seed,status='rejected',reason=e.reason,step=e.step)
                row.update({f'metric_{k}':v for k,v in e.metrics.items()}); audit.append(row)
            attempts+=1
        if accepted<n:
            pd.DataFrame(audit).to_csv((root/'tables' )/'dataset_rollout_audit.csv',index=False)
            reasons=pd.DataFrame(audit); reasons=reasons[(reasons['split']==split)&(reasons['status']=='rejected')]['reason'].value_counts().to_dict()
            raise RuntimeError(f'Could collect only {accepted}/{n} valid {split} rollouts after {attempts} deterministic attempts. Rejections: {reasons}')
        keys=['features','ylocal','ywrench','ywrench_total','ywrench_param','ywrench_dynamic','basis','r','slope_max','state','hidden_params']
        out={k:np.concatenate([x[k] for x in rollouts],axis=0) for k in keys}
        out['traj_len']=steps; out['n_traj']=n; bundles[split]=out
        summary.append(dict(split=split,trajectories=n,steps_per_trajectory=steps,samples=n*steps,family='/'.join(fams),region=region,param_mode=pm,
                            attempts=attempts,rejected=attempts-n,acceptance_rate=n/attempts))
        print(f'{split}: accepted {n}/{attempts} candidate episodes')
    audit_df=pd.DataFrame(audit); audit_df.to_csv((root/'tables' )/'dataset_rollout_audit.csv',index=False)
    return bundles,pd.DataFrame(summary)
