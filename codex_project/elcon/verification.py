"""Frozen physics stress checks plus stricter endpoint tolerance."""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .config import CFG
from .physics import (ANCHORS, CATENARY_ENDPOINT_TOL_M, EA_NOM, MU_NOM, TMIN, TMAX,
                      advance_modes_exact, cable_geometry, catenary_forces, command_to_rest_length,
                      elastic_catenary_force, modal_force_correction, ortho_basis,
                      rigid_forward_about_O, wrench_from_forces)
from .reference import inverse_reference_wrench, make_braking_trajectory, make_trajectory

def verify_physics(mode):
    VER=[]
    def add_ver(name,value,limit,passed): VER.append(dict(test=name,value=float(value),limit=str(limit),passed=bool(passed)))

    p0=np.array([0.,0.,2.0]); R0=np.eye(3); geo0=cable_geometry(p0,R0)
    add_ver('nominal_wrench_matrix_rank',np.linalg.matrix_rank(geo0['W']),'== 6',np.linalg.matrix_rank(geo0['W'])==6)
    T0=np.full(8,400.0); L00=command_to_rest_length(geo0,T0)
    F0,d0=catenary_forces(geo0,L00); add_ver('max_catenary_endpoint_residual_m',d0['max_resid'],'<1e-5',d0['success'] and d0['max_resid']<CATENARY_ENDPOINT_TOL_M)
    # L2 collapses exactly to L1 when modal states are zero and true parameters equal nominal.
    # At fixed geometry find a bounded command balancing gravity and its moment about O.
    def equilibrium_residual(tension):
        force, diag = catenary_forces(geo0, command_to_rest_length(geo0,tension))
        if not diag["success"]:
            raise RuntimeError("Catenary failure during static equilibrium verification")
        a, alpha = rigid_forward_about_O(R0, np.zeros(3), wrench_from_forces(geo0["r"],force))
        return np.r_[a, alpha]

    sol = least_squares(equilibrium_residual,T0,bounds=(TMIN,TMAX),
                        gtol=1e-12,xtol=1e-12,ftol=1e-12)
    error = equilibrium_residual(sol.x)
    for label, value in [("static_translation_balance_m_s2",np.linalg.norm(error[:3])),
                         ("static_rotation_balance_rad_s2",np.linalg.norm(error[3:]))]:
        add_ver(label,value,"<1e-7",sol.success and value<1e-7)
    q0=np.zeros((8,CFG['n_modes_ref'],3)); dFm,_=modal_force_correction(geo0,F0,q0,EA_NOM,L00)
    add_ver('L2_to_L1_zero_modal_force_error_N',np.linalg.norm(dFm),'<1e-10',np.linalg.norm(dFm)<1e-10)
    # Analytical modal frequency sanity at cable 1.
    Tbar=np.linalg.norm(F0[0]); f1=1/(2*geo0['L'][0])*np.sqrt(Tbar/MU_NOM)
    add_ver('first_mode_frequency_Hz',f1,'0.5<f<20',0.5<f1<20)
    # Free-decay exact update should decay for positive modal damping.
    q=np.zeros((8,1,3)); qd=np.zeros_like(q); e1,e2=ortho_basis(geo0['u']); q[:,0,:]=0.01*e1
    amp0=np.linalg.norm(q); zeta=.012
    for _ in range(int(12/CFG['dt'])):
        q,qd=advance_modes_exact(q,qd,geo0,F0,np.zeros(3),np.zeros(3),np.zeros(3),MU_NOM,zeta,CFG['dt'])
    amp1=np.linalg.norm(q); add_ver('modal_free_decay_ratio',amp1/amp0,'<0.25',amp1/amp0<0.25)

    # Numerical convergence of the reduced modal reference under a time-varying endpoint excitation.
    def modal_probe(nm,dtp,Tsec=1.2):
        qq=np.zeros((8,nm,3)); vv=np.zeros_like(qq); out=[]; tt=[]; nstep=int(round(Tsec/dtp))
        for kk in range(nstep):
            t=kk*dtp; aa=np.array([0.45*np.sin(2*np.pi*2.7*t),0.28*np.sin(2*np.pi*3.2*t+.3),0.18*np.sin(2*np.pi*2.2*t+.7)])
            qq,vv=advance_modes_exact(qq,vv,geo0,F0,aa,np.zeros(3),np.zeros(3),MU_NOM,.012,dtp)
            df,_=modal_force_correction(geo0,F0,qq,EA_NOM,L00); out.append(wrench_from_forces(geo0['r'],df));tt.append((kk+1)*dtp)
        return np.asarray(tt),np.asarray(out)

    tc,wc=modal_probe(CFG['n_modes_ref'],CFG['dt']); tf,wf=modal_probe(CFG['n_modes_ref'],CFG['dt']/2)
    wf_aligned=wf[1::2][:len(wc)]; dt_rel=np.sqrt(np.mean((wc-wf_aligned)**2))/max(np.sqrt(np.mean(wf_aligned**2)),1e-12)
    add_ver('modal_time_step_relative_RMS',dt_rel,'<0.08',dt_rel<0.08)
    _,wm=modal_probe(CFG['n_modes_ref']+2,CFG['dt']/2); wm_aligned=wm[1::2][:len(wc)]
    mode_rel=np.sqrt(np.mean((wf_aligned-wm_aligned)**2))/max(np.sqrt(np.mean(wm_aligned**2)),1e-12)
    add_ver('modal_truncation_relative_RMS',mode_rel,'<0.08',mode_rel<0.08)

    # Reference trajectory respects published velocity/acceleration limits with margin.
    trv=make_trajectory(123,300,CFG['dt'],id_excitation=True,rot_deg=15)
    vm=np.max(np.linalg.norm(trv['v'],axis=1)); am=np.max(np.linalg.norm(trv['a'],axis=1))
    add_ver('trajectory_max_speed_mps',vm,'<3.0',vm<3.0); add_ver('trajectory_max_accel_mps2',am,'<6.0',am<6.0)
    brv=make_braking_trajectory(321,500,CFG['dt']); br_vm=np.max(np.linalg.norm(brv['v'],axis=1)); br_am=np.max(np.linalg.norm(brv['a'],axis=1))
    add_ver('braking_max_speed_mps',br_vm,'<3.0',br_vm<3.0); add_ver('braking_max_accel_mps2',br_am,'<6.0',br_am<6.0)
    # Inverse/forward Newton-Euler consistency about the non-COM reference point O.
    errs=[]
    for kk in [25,100,220]:
        hc=inverse_reference_wrench(trv,kk); aa,al=rigid_forward_about_O(trv['R'][kk],trv['omega'][kk],hc)
        errs.append(np.linalg.norm(aa-trv['a'][kk])+np.linalg.norm(al-trv['alpha'][kk]))
    rb_err=max(errs); add_ver('rigid_inverse_forward_consistency',rb_err,'<1e-9',rb_err<1e-9)


    # Robust catenary-solver stress test over the declared pose/material envelope, including
    # temporarily slack/sagging states with L0 slightly longer than the instantaneous chord.
    rng_cat=np.random.default_rng(20262202); ncat=64 if mode=='SMOKE' else 320
    cat_fail=0; cat_maxres=0.0
    for jj in range(ncat):
        p=np.array([rng_cat.uniform(-5.0,5.0),rng_cat.uniform(-3.5,3.5),rng_cat.uniform(0.7,4.5)])
        axis=rng_cat.normal(size=3); axis/=max(np.linalg.norm(axis),1e-12); ang=rng_cat.uniform(0,np.deg2rad(55.0))
        Rm=Rotation.from_rotvec(axis*ang).as_matrix(); gg=cable_geometry(p,Rm); ii=int(rng_cat.integers(0,8))
        L=float(gg['L'][ii])
        if jj%2==0:
            Tcmd=float(rng_cat.uniform(TMIN,TMAX)); L0=L/(1.0+Tcmd/EA_NOM)
        else:
            # Endpoint motion after a previous command can make the current chord shorter than L0.
            L0=L*float(rng_cat.uniform(0.985,1.055))
        fcat,dcat=elastic_catenary_force(gg['B'][ii],ANCHORS[ii],L0,EA_NOM*rng_cat.uniform(.84,1.16),MU_NOM*rng_cat.uniform(.90,1.10))
        cat_fail+=int(not dcat['success']); cat_maxres=max(cat_maxres,float(dcat['residual']))
    add_ver('catenary_solver_stress_failures',cat_fail,'== 0',cat_fail==0)
    add_ver('catenary_solver_stress_max_residual_m',cat_maxres,'<1e-5',cat_maxres<CATENARY_ENDPOINT_TOL_M)

    return pd.DataFrame(VER)
