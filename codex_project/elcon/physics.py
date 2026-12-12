"""Final-study world-frame physics and tension allocation (notebook cells 4, 7, 8, 10)."""

import math

import numpy as np
from scipy.optimize import least_squares, lsq_linear, root
from scipy.spatial.transform import Rotation

from .config import CFG

G=9.81
ANCHORS=np.array([
    [-7.5,-5.5,6.0],[-7.5,-5.5,6.0],[-7.5,5.5,6.0],[-7.5,5.5,6.0],
    [ 7.5, 5.5,6.0],[ 7.5, 5.5,6.0],[ 7.5,-5.5,6.0],[ 7.5,-5.5,6.0]],dtype=float)
ATTACH_RAW=np.array([
    [ .5,-.5,0.],[-.5,.5,1.],[-.5,-.5,0.],[ .5,.5,1.],
    [-.5, .5,0.],[ .5,-.5,1.],[ .5, .5,0.],[-.5,-.5,1.]],dtype=float)
# Keep the published CoGiRo platform reference frame O.  The rigid-body state p,R is the pose of O, not the COM.
ATTACH=ATTACH_RAW.copy()

M_NOM=79.0
M_LOAD=200.0
I_ORIGIN_NOM=np.array([[62.0,-0.32,-0.02],[-0.32,60.0,4.50],[-0.02,4.50,22.0]])
H_NOM=np.array([0.0,-7.5,0.0]) # published first moments [kg m] about body-frame origin O
COM_NOM=H_NOM/M_NOM
# Convert the published inertia about O to inertia about the COM using the parallel-axis theorem.
I_COM_NOM=I_ORIGIN_NOM-M_NOM*((COM_NOM@COM_NOM)*np.eye(3)-np.outer(COM_NOM,COM_NOM))
I_ORIGIN_LOAD=np.array([[132.0,0.0,-3.0],[0.0,135.0,-2.0],[-3.0,-2.0,45.0]])
H_LOAD=np.array([-28.0,-7.5,0.0])
COM_LOAD=H_LOAD/M_LOAD
I_COM_LOAD=I_ORIGIN_LOAD-M_LOAD*((COM_LOAD@COM_LOAD)*np.eye(3)-np.outer(COM_LOAD,COM_LOAD))
assert np.all(np.linalg.eigvalsh(I_COM_NOM)>0) and np.all(np.linalg.eigvalsh(I_COM_LOAD)>0)

# Published CoGiRo 4-mm steel cable properties from the additive-manufacturing characterization.
CABLE_DIAMETER_M=0.004
# Izard et al. explicitly report that the ISO two-point EA=860 kN is misleading at low force;
# their low-force effective slope is about 339 kN.  V3 therefore uses 339 kN as a
# transparent linearized constitutive approximation over the main 150--1500 N operating range.
EA_NOM=339e3              # N, low-force effective axial rigidity approximation
MU_NOM=0.0685             # kg/m
TMAX_HARDWARE=CFG['Tmax_hardware_N']
TMAX=CFG['Tmax_operating_N']
TMIN=CFG['Tmin_nominal_N']; TREF=CFG['Tref_N']

# ============================================================
# 3. Geometry, rigid-body dynamics, normalized QP
# ============================================================
def cable_geometry(p,Rm,v=None,omega=None):
    r=(Rm@ATTACH.T).T; B=p+r; ell=ANCHORS-B
    L=np.linalg.norm(ell,axis=1)
    if not np.isfinite(L).all() or (L <= 1e-9).any():
        raise ValueError("Nonfinite or degenerate cable geometry")
    u=ell/L[:,None]
    if v is None: v=np.zeros(3)
    if omega is None: omega=np.zeros(3)
    Bv=v[None,:]+np.cross(np.repeat(omega[None,:],8,axis=0),r)
    dL=-np.einsum('ij,ij->i',u,Bv)
    W=np.vstack([u.T,np.cross(r,u).T])
    return dict(r=r,B=B,ell=ell,L=L,u=u,Bv=Bv,dL=dL,W=W)

def ortho_basis(u):
    u=np.asarray(u); z=np.array([0.,0.,1.]); x=np.array([1.,0.,0.])
    e1=np.cross(np.tile(z,(len(u),1)),u); n=np.linalg.norm(e1,axis=1)
    mask=n<1e-7
    if np.any(mask):
        e1[mask]=np.cross(np.tile(x,(mask.sum(),1)),u[mask]); n[mask]=np.linalg.norm(e1[mask],axis=1)
    e1/=n[:,None]; e2=np.cross(u,e1); e2/=np.linalg.norm(e2,axis=1)[:,None]
    return e1,e2

def wrench_from_forces(r,F):
    return np.r_[F.sum(axis=0),np.cross(r,F).sum(axis=0)]

def inertia_world(Rm,Ibody): return Rm@Ibody@Rm.T

def rigid_forward_about_O(Rm,omega,h_cable,m=M_NOM,Icom=I_COM_NOM,com=COM_NOM,h_ext=None):
    # Newton-Euler dynamics for the published platform reference point O with a fixed COM offset.
    # h_cable and h_ext are wrenches about O in world coordinates; gravity acts at the COM.
    if h_ext is None: h_ext=np.zeros(6)
    c=Rm@com; Iw=inertia_world(Rm,Icom); gvec=np.array([0.,0.,-G])
    Ftotal=h_cable[:3]+h_ext[:3]+m*gvec
    tauO_total=h_cable[3:]+h_ext[3:]+np.cross(c,m*gvec)
    alpha=np.linalg.solve(Iw,tauO_total-np.cross(c,Ftotal)-np.cross(omega,Iw@omega))
    aO=Ftotal/m+np.cross(c,alpha)-np.cross(omega,np.cross(omega,c))
    return aO,alpha

def orientation_error_world(Rd,R): return Rotation.from_matrix(Rd@R.T).as_rotvec()

def desired_wrench(p,Rm,v,omega,ref,m_nom=M_NOM,Icom_nom=I_COM_NOM,com_nom=COM_NOM):
    # Computed-wrench/PD about the published platform reference point O.
    # COM offset is retained; gravity acts at the COM rather than being silently applied at O.
    Kp=np.diag([5.0,5.0,6.0]); Kd=np.diag([4.5,4.5,5.0])
    KpR=np.diag([7.0,7.0,6.0]); KdR=np.diag([4.5,4.5,4.0])
    aO_cmd=ref['a']+Kp@(ref['p']-p)+Kd@(ref['v']-v)
    eR=orientation_error_world(ref['R'],Rm); ew=ref['omega']-omega
    alpha_cmd=ref['alpha']+KpR@eR+KdR@ew
    c=Rm@com_nom; Iw=inertia_world(Rm,Icom_nom)
    aC_cmd=aO_cmd+np.cross(alpha_cmd,c)+np.cross(omega,np.cross(omega,c))
    gvec=np.array([0.,0.,-G])
    F_cable=m_nom*(aC_cmd-gvec)
    tau_com=Iw@alpha_cmd+np.cross(omega,Iw@omega)
    tau_O=tau_com+np.cross(c,F_cable)
    return np.r_[F_cable,tau_O]

def allocate_tensions(W,h,Tprev=None,tmin=TMIN,tmax=TMAX,tref=TREF,mass_scale=M_NOM):
    # Dimensionless wrench residual: force divided by mg, moment by mg*1m.
    if Tprev is None: Tprev=np.full(8,tref)
    Fs=mass_scale*G; Ms=Fs*1.0; Sh=np.diag([1/Fs]*3+[1/Ms]*3); Ts=1000.0
    lr,ls=CFG['qp_lambda_ref'],CFG['qp_lambda_smooth']
    A=np.vstack([Sh@W,np.sqrt(lr)/Ts*np.eye(8),np.sqrt(ls)/Ts*np.eye(8)])
    b=np.r_[Sh@h,np.sqrt(lr)/Ts*np.full(8,tref),np.sqrt(ls)/Ts*Tprev]
    sol=lsq_linear(A,b,bounds=(tmin,tmax),tol=1e-8,lsmr_tol='auto',max_iter=120)
    T=sol.x; wr=Sh@(W@T-h)
    return T,dict(success=bool(sol.success),status=int(sol.status),normalized_wrench_residual=float(np.linalg.norm(wr)),
                  active_fraction=float(np.mean((T<tmin+2.0)|(T>tmax-2.0))))
# ============================================================
# 4. L1: extensible quasi-static catenary model
# ============================================================
CATENARY_ENDPOINT_TOL_M = 1e-5

def elastic_catenary_force(B,A,L0,EA,mu,guess=None):
    """Robust extensible-catenary endpoint equilibrium.

    Numerical strategy
    ------------------
    1) Fast continuation roots are attempted from the preceding equilibrium and from a
       straight-cable elastic estimate.
    2) Only if those fail, a transformed least-squares rescue is used with
       y=(log(H), V0/H).  H>0 is therefore enforced by construction and the vertical
       force scale is nondimensionalized by H.  Several deterministic starts are tried
       and the physically best endpoint-compatibility residual is retained.

    The physical catenary equations are unchanged.  The rescue path is required because
    a moving platform can temporarily make L0 greater than the instantaneous chord length;
    that is a valid sagging-cable state, not a reason to declare the reference plant invalid.
    """
    delta=np.asarray(A,float)-np.asarray(B,float); L=float(np.linalg.norm(delta))
    if not np.isfinite([L,L0,EA,mu]).all() or L<1e-9 or L0<=0 or EA<=0 or mu<0:
        raise ValueError('Invalid cable geometry/material/rest length')
    u=delta/L; X=float(np.linalg.norm(delta[:2])); Z=float(delta[2])
    if mu < 1e-12 or X < 1e-10:
        # Taut axial solution. In the vertical case cable weight redistributes tension.
        midpoint = EA * (L / L0 - 1.0)
        half_weight = 0.5 * mu * G * L0 if X < 1e-10 else 0.0
        lower = midpoint - np.sign(Z) * half_weight
        upper = midpoint + np.sign(Z) * half_weight
        success = min(lower, upper) >= 0
        return max(lower, 0.0)*u, dict(
            success=bool(success), residual=0.0 if success else np.inf,
            T_lower=max(lower, 0.0), T_upper=max(upper, 0.0),
            T_min_along=max(min(lower, upper), 0.0), T_max_along=max(lower, upper, 0.0),
            H=0.0, V0=max(lower, 0.0)*u[2], nfev=0, fallback=False,
            solver_stage='straight_limit' if success else 'unsupported_slack_limit')

    w=mu*G; eh=np.array([delta[0]/X,delta[1]/X,0.0])
    Test=max(EA*(L/L0-1.0),50.0)
    Hphys=max(Test*X/L,10.0); Vphys=Test*Z/L-0.5*w*L0

    def eqHV(H,V0):
        H=max(float(H),1e-12); V0=float(V0); V1=V0+w*L0
        x=H*L0/EA+H/w*(np.arcsinh(V1/H)-np.arcsinh(V0/H))
        z=(V0*L0+0.5*w*L0**2)/EA+(np.hypot(H,V1)-np.hypot(H,V0))/w
        return np.array([x-X,z-Z],dtype=float)

    candidates=[]; nfev=0
    def register(H,V0,stage,n=0):
        nonlocal nfev
        nfev+=int(n)
        if not (np.isfinite(H) and np.isfinite(V0) and H>0): return
        r=float(np.linalg.norm(eqHV(H,V0)))
        if np.isfinite(r): candidates.append((r,float(H),float(V0),stage))

    starts=[]
    if guess is not None and np.size(guess)==2 and np.isfinite(guess).all() and float(guess[0])>0:
        starts.append((float(guess[0]),float(guess[1]),'continuation_root'))
    starts.append((Hphys,Vphys,'physical_root'))

    # Fast path: at most two small Newton/hybrid solves.
    used=[]
    for H0,V00,stage in starts:
        key=(round(math.log(max(H0,1e-12)),5),round(V00/max(H0,1.0),5))
        if key in used: continue
        used.append(key)
        try:
            sol=root(lambda z:eqHV(z[0],z[1]),[H0,V00],method='hybr',options={'xtol':1e-10,'maxfev':60})
            H,V0=float(sol.x[0]),float(sol.x[1]); register(H,V0,stage,getattr(sol,'nfev',0))
            if candidates and candidates[-1][0] < 1e-7:
                break
        except (FloatingPointError, ValueError, OverflowError):
            pass

    best=min(candidates,key=lambda x:x[0]) if candidates else (np.inf,np.nan,np.nan,'none')

    # Robust rescue for slack/sagging or poor-continuation geometries.
    if best[0] >= CATENARY_ENDPOINT_TOL_M:
        Hcap=max(2.0e5,50.0*CFG['Tmax_hardware_N'],20.0*Hphys)
        smax=250.0; sx=max(X,0.25); sz=max(abs(Z),0.25)
        def rr(y):
            H=math.exp(float(y[0])); s=float(y[1]); V0=s*H; r=eqHV(H,V0)
            return np.array([r[0]/sx,r[1]/sz])
        ystarts=[]
        for H0,V00,_ in starts:
            Hc=float(np.clip(H0,1e-3,Hcap*0.99)); ystarts.append([math.log(Hc),float(np.clip(V00/Hc,-0.9*smax,0.9*smax))])
        sgeom=float(np.clip(Z/max(X,1e-8),-20.0,20.0))
        for hf in (0.2,1.0,5.0):
            Hc=float(np.clip(Hphys*hf,1e-3,Hcap*0.99)); ystarts.append([math.log(Hc),sgeom])
        # Deterministic unique starts only.
        seen=set()
        for y0 in ystarts:
            key=(round(float(y0[0]),6),round(float(y0[1]),6))
            if key in seen: continue
            seen.add(key)
            try:
                ls=least_squares(rr,np.asarray(y0,float),
                    bounds=([math.log(1e-5),-smax],[math.log(Hcap),smax]),
                    max_nfev=140,xtol=1e-11,ftol=1e-11,gtol=1e-11,x_scale='jac')
                H=math.exp(float(ls.x[0])); V0=float(ls.x[1])*H
                register(H,V0,'transformed_rescue',getattr(ls,'nfev',0))
                if candidates and candidates[-1][0] < 1e-8: break
            except (FloatingPointError, ValueError, OverflowError):
                pass
        best=min(candidates,key=lambda x:x[0]) if candidates else best

    resid,H,V0,stage=best
    success=bool(np.isfinite(resid) and resid<CATENARY_ENDPOINT_TOL_M and np.isfinite(H) and H>0)
    if not np.isfinite(H) or H<=0:
        # Return finite diagnostics; caller decides whether the failed equilibrium is fatal.
        H=max(Hphys,1e-6); V0=Vphys
    V1=V0+w*L0
    # IMPORTANT: do not clip the reference force. Hardware overload is measured separately.
    f=np.array([H*eh[0],H*eh[1],V0],dtype=float)
    Tlower=float(np.linalg.norm(f)); Tupper=float(np.hypot(H,V1))
    vmin=0.0 if V0*V1<=0 else min(abs(V0),abs(V1))
    Tmin_along=float(np.hypot(H,vmin)); Tmax_along=max(Tlower,Tupper)
    return f,dict(success=success,residual=float(resid),T_lower=Tlower,T_upper=Tupper,
                  T_min_along=Tmin_along,T_max_along=Tmax_along,H=float(H),V0=float(V0),
                  nfev=int(nfev),fallback=(stage=='transformed_rescue'),solver_stage=stage)

def catenary_forces(geo,L0,EA=EA_NOM,mu=MU_NOM,guesses=None):
    F=np.zeros((8,3)); ok=True; maxres=0.; tl=np.zeros(8); tu=np.zeros(8); tmin=np.zeros(8); tmax=np.zeros(8)
    nxt=np.zeros((8,2)); fallback_count=0; nfev=0; residuals=np.zeros(8); stages=[]
    if guesses is not None: guesses=np.asarray(guesses,float)
    for i in range(8):
        gg=None if guesses is None else guesses[i]
        F[i],d=elastic_catenary_force(geo['B'][i],ANCHORS[i],float(L0[i]),EA,mu,guess=gg)
        ok=ok and d['success']; maxres=max(maxres,d['residual']); residuals[i]=d['residual']
        tl[i]=d['T_lower']; tu[i]=d['T_upper']; tmin[i]=d['T_min_along']; tmax[i]=d['T_max_along']
        nxt[i]=[d['H'],d['V0']]; fallback_count+=int(d.get('fallback',False)); nfev+=int(d.get('nfev',0)); stages.append(d.get('solver_stage',''))
    return F,dict(success=ok,max_resid=maxres,residuals=residuals,T_lower=tl,T_upper=tu,T_min_along=tmin,T_max_along=tmax,
                  guesses=nxt,fallback_count=fallback_count,nfev=nfev,solver_stages=stages)

def command_to_rest_length(geo,Tcmd):
    # Reduced low-level mapping: nominal straight-cable elastic conversion.
    return geo['L']/(1.0+np.asarray(Tcmd)/EA_NOM)
# ============================================================
# 5A. Stateful modal dynamics and L2 endpoint forces
# ============================================================
def modal_force_correction(geo,Fstatic,q,EA=None,L0=None):
    # q: [8,modes,3] world-vector modal amplitudes; sine modes vanish at endpoints.
    # Besides the endpoint tangent rotation, retain the O(q^2) small-slope geometric elongation
    #   Delta L ~= 1/2 int |y_s|^2 ds = sum_n (n*pi)^2 |q_n|^2 / (4 L).
    # This creates a physically interpretable dynamic tension increment rather than changing only direction.
    ns=np.arange(1,q.shape[1]+1,dtype=float)
    slope=np.einsum('m,imj->ij',ns*np.pi,q)/geo['L'][:,None]
    slope-=geo['u']*np.einsum('ij,ij->i',slope,geo['u'])[:,None]
    T=np.maximum(np.linalg.norm(Fstatic,axis=1),1e-9)
    if EA is not None and L0 is not None:
        q2=np.sum(q*q,axis=2)
        dLgeom=np.sum(((ns*np.pi)[None,:]**2)*q2,axis=1)/(4.0*np.maximum(geo['L'],1e-9))
        dT=np.asarray(EA)*dLgeom/np.maximum(np.asarray(L0),1e-9)
        Tdyn=T+np.maximum(dT,0.0)
    else:
        Tdyn=T
    t0=Fstatic/T[:,None]; td=t0+slope; td/=np.maximum(np.linalg.norm(td,axis=1)[:,None],1e-12)
    Fdyn=Tdyn[:,None]*td
    return Fdyn-Fstatic,slope

def advance_modes_exact(q,qd,geo,Fstatic,a,alpha,omega,mu,zeta,dt):
    # Exact update of each damped oscillator under piecewise-constant forcing over one plant step.
    r=geo['r']
    aB=a[None,:]+np.cross(np.repeat(alpha[None,:],8,0),r)+np.cross(np.repeat(omega[None,:],8,0),np.cross(np.repeat(omega[None,:],8,0),r))
    Pacc=aB-geo['u']*np.einsum('ij,ij->i',aB,geo['u'])[:,None]
    T=np.maximum(np.linalg.norm(Fstatic,axis=1),50.0)
    for m in range(q.shape[1]):
        n=float(m+1); wn=n*np.pi/geo['L']*np.sqrt(T/mu)
        z=np.clip(float(zeta),1e-5,0.20); aa=z*wn; bb=wn*np.sqrt(max(1-z*z,1e-8))
        forc=-(2.0/(n*np.pi))*Pacc; qss=forc/(wn[:,None]**2)
        x=q[:,m,:]-qss; vv=qd[:,m,:]
        ee=np.exp(-aa*dt)[:,None]; cc=np.cos(bb*dt)[:,None]; ss=np.sin(bb*dt)[:,None]
        C=(vv+aa[:,None]*x)/bb[:,None]
        xnew=ee*(x*cc+C*ss)
        vnew=ee*(vv*cc-((aa[:,None]*vv+(wn[:,None]**2)*x)/bb[:,None])*ss)
        q[:,m,:]=xnew+qss; qd[:,m,:]=vnew
        q[:,m,:]-=geo['u']*np.einsum('ij,ij->i',q[:,m,:],geo['u'])[:,None]
        qd[:,m,:]-=geo['u']*np.einsum('ij,ij->i',qd[:,m,:],geo['u'])[:,None]
    return q,qd

def dynamic_cable_forces(geo,L0,q,EA_true,MU_true,guesses=None):
    Fstat,diag=catenary_forces(geo,L0,EA_true,MU_true,guesses=guesses)
    dF,slope=modal_force_correction(geo,Fstat,q,EA_true,L0)
    return Fstat+dF,Fstat,slope,diag

def random_modal_state(rng,geo,nm,amp_m=0.012):
    # Hidden initial vibration state.  Amplitude decays with mode number and is transverse to each cable.
    e1,e2=ortho_basis(geo['u']); q=np.zeros((8,nm,3)); qd=np.zeros_like(q)
    for mm in range(nm):
        n=mm+1; a=amp_m/(n*n); vscale=0.050/n
        c1=rng.normal(0,a,8); c2=rng.normal(0,a,8); v1=rng.normal(0,vscale,8); v2=rng.normal(0,vscale,8)
        q[:,mm,:]=c1[:,None]*e1+c2[:,None]*e2; qd[:,mm,:]=v1[:,None]*e1+v2[:,None]*e2
    return q,qd

def integrate_rigid_state(state,acc,alpha,dt):
    # Trapezoidal kinematic update under piecewise-constant acceleration.  World-frame
    # angular velocity is integrated with the midpoint angular rate.
    v0=state['v'].copy(); w0=state['omega'].copy()
    v1=v0+dt*acc; w1=w0+dt*alpha
    state['p']=state['p']+0.5*dt*(v0+v1)
    state['R']=Rotation.from_rotvec(0.5*(w0+w1)*dt).as_matrix()@state['R']
    state['v']=v1; state['omega']=w1
    return state
