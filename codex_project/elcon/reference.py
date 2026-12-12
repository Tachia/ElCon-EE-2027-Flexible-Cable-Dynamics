"""Frozen reference generation (final notebook cell 11)."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .physics import COM_NOM, G, I_COM_NOM, M_NOM, inertia_world

# ============================================================
# 6. Reference trajectory generation with published CoGiRo motion limits
# ============================================================
def make_trajectory(seed,N,dt,family='multisine',region='interior',freq_scale=1.0,rot_deg=15.0,id_excitation=False,excitation_band=None):
    rng=np.random.default_rng(seed); t=np.arange(N)*dt
    if region=='interior': center=np.array([rng.uniform(-.7,.7),rng.uniform(-.5,.5),rng.uniform(1.65,2.45)])
    elif region=='intermediate': center=np.array([rng.choice([-1,1])*rng.uniform(1.4,2.8),rng.choice([-1,1])*rng.uniform(.7,1.6),rng.uniform(1.45,2.4)])
    else:
        centers=np.array([[-3.85,1.2,1.8],[-3.0,2.0,1.7],[4.0,-1.0,1.7],[4.3,-2.0,1.7]])
        center=centers[rng.integers(len(centers))]
    amp=np.array([rng.uniform(.25,.65),rng.uniform(.18,.45),rng.uniform(.12,.30)])
    if region=='boundary': amp*=.42
    f=np.array([rng.uniform(.08,.25),rng.uniform(.09,.28),rng.uniform(.07,.22)])*freq_scale
    ph=rng.uniform(0,2*np.pi,3)
    if family=='figure8':
        ff=f[0]; p=center+np.c_[amp[0]*np.sin(2*np.pi*ff*t),amp[1]*np.sin(4*np.pi*ff*t+.2),amp[2]*np.sin(2*np.pi*.7*ff*t+.5)]
    elif family=='chirp':
        f0=.06*freq_scale; kk=.06*freq_scale/max(t[-1],1e-3); phase=2*np.pi*(f0*t+.5*kk*t*t)
        p=center+np.c_[amp[0]*np.sin(phase),amp[1]*np.sin(1.25*phase+.4),amp[2]*np.sin(.8*phase+.8)]
    elif family=='ellipse':
        ff=f[0]; p=center+np.c_[amp[0]*np.cos(2*np.pi*ff*t),amp[1]*np.sin(2*np.pi*ff*t),amp[2]*np.sin(4*np.pi*.7*ff*t+.3)]
    else:
        p=center+np.c_[amp[0]*np.sin(2*np.pi*f[0]*t+ph[0])+0.18*amp[0]*np.sin(2*np.pi*1.9*f[0]*t),
                       amp[1]*np.sin(2*np.pi*f[1]*t+ph[1])+0.18*amp[1]*np.sin(2*np.pi*1.7*f[1]*t+.3),
                       amp[2]*np.sin(2*np.pi*f[2]*t+ph[2])]
    if id_excitation:
        # Millimetric high-frequency endpoint excitation makes hidden cable modes observable without
        # violating the published CoGiRo translational acceleration envelope.  Training and OOD
        # frequency bands are deliberately disjoint.
        if excitation_band is not None: lo,hi=float(excitation_band[0]),float(excitation_band[1])
        elif id_excitation=='ood': lo,hi=4.2,5.2
        else: lo,hi=1.8,4.0
        fh=rng.uniform(lo,hi,3); ah=np.array([.0070,.0055,.0045])*rng.uniform(.75,1.15,3)
        p+=np.c_[ah[0]*np.sin(2*np.pi*fh[0]*t+rng.random()),ah[1]*np.sin(2*np.pi*fh[1]*t+rng.random()),ah[2]*np.sin(2*np.pi*fh[2]*t+rng.random())]
    v=np.gradient(p,dt,axis=0,edge_order=2); a=np.gradient(v,dt,axis=0,edge_order=2)
    # Enforce the published CoGiRo ~3 m/s and ~6 m/s^2 performance envelope with margin.
    vmax=np.max(np.linalg.norm(v,axis=1)); amax=np.max(np.linalg.norm(a,axis=1))
    scale=max(vmax/2.7,math.sqrt(max(amax/5.4,1.0)),1.0)
    if scale>1.0:
        p=center+(p-center)/scale; v=np.gradient(p,dt,axis=0,edge_order=2); a=np.gradient(v,dt,axis=0,edge_order=2)
    ar=np.deg2rad(rot_deg)*rng.uniform(.55,1.0,3); fr=np.array([.10,.13,.16])*freq_scale*rng.uniform(.8,1.2,3); phr=rng.uniform(0,2*np.pi,3)
    rv=np.c_[ar[0]*np.sin(2*np.pi*fr[0]*t+phr[0]),ar[1]*np.sin(2*np.pi*fr[1]*t+phr[1]),ar[2]*np.sin(2*np.pi*fr[2]*t+phr[2])]
    R=np.array([Rotation.from_rotvec(x).as_matrix() for x in rv]); omega=np.zeros((N,3))
    for k in range(N-1): omega[k]=Rotation.from_matrix(R[k+1]@R[k].T).as_rotvec()/dt
    omega[-1]=omega[-2]; alpha=np.gradient(omega,dt,axis=0,edge_order=2)
    return dict(t=t,p=p,v=v,a=a,R=R,omega=omega,alpha=alpha,family=family,region=region)

def make_braking_trajectory(seed,N,dt):
    # Smooth but rapid stop: ~0.8 m/s cruise followed by ~4 m/s^2 braking, within published CoGiRo limits.
    rng=np.random.default_rng(seed); t=np.arange(N)*dt; center=np.array([-1.2,0.0,2.0])
    sig=lambda x: 1.0/(1.0+np.exp(-np.clip(x,-60,60)))
    vx=0.8*(sig((t-0.8)/0.15)-sig((t-3.0)/0.05))
    x=center[0]+np.cumsum(vx)*dt
    y=center[1]+0.12*np.sin(2*np.pi*0.18*t+0.3); z=center[2]+0.08*np.sin(2*np.pi*0.16*t+0.6)
    p=np.c_[x,y,z]; v=np.gradient(p,dt,axis=0,edge_order=2); a=np.gradient(v,dt,axis=0,edge_order=2)
    rv=np.c_[np.deg2rad(5)*np.sin(2*np.pi*.12*t),np.deg2rad(4)*np.sin(2*np.pi*.15*t+.3),np.deg2rad(6)*np.sin(2*np.pi*.10*t+.5)]
    R=np.array([Rotation.from_rotvec(xx).as_matrix() for xx in rv]); omega=np.zeros((N,3))
    for k in range(N-1): omega[k]=Rotation.from_matrix(R[k+1]@R[k].T).as_rotvec()/dt
    omega[-1]=omega[-2]; alpha=np.gradient(omega,dt,axis=0,edge_order=2)
    return dict(t=t,p=p,v=v,a=a,R=R,omega=omega,alpha=alpha,family='sudden_braking',region='intermediate')

def inverse_reference_wrench(ref,k,m=M_NOM,Icom=I_COM_NOM,com=COM_NOM):
    Rm=ref['R'][k]; om=ref['omega'][k]; al=ref['alpha'][k]; c=Rm@com; Iw=inertia_world(Rm,Icom)
    aC=ref['a'][k]+np.cross(al,c)+np.cross(om,np.cross(om,c)); gvec=np.array([0.,0.,-G])
    Fc=m*(aC-gvec); tau=Iw@al+np.cross(om,Iw@om)+np.cross(c,Fc)
    return np.r_[Fc,tau]


def _recompute_translation(ref,dt):
    ref['v']=np.gradient(ref['p'],dt,axis=0,edge_order=2); ref['a']=np.gradient(ref['v'],dt,axis=0,edge_order=2); return ref

def _limit_translation(ref,dt,vlim=2.7,alim=5.4):
    _recompute_translation(ref,dt); vmax=float(np.max(np.linalg.norm(ref['v'],axis=1))); amax=float(np.max(np.linalg.norm(ref['a'],axis=1)))
    scale=max(vmax/vlim,math.sqrt(max(amax/alim,1.0)),1.0)
    if scale>1.0:
        c=ref['p'][0].copy(); ref['p']=c+(ref['p']-c)/scale; _recompute_translation(ref,dt)
    return ref

def add_fixed_micro_excitation(ref,seed,dt,band=(3.0,3.8),amp_m=(0.0050,0.0040,0.0035)):
    rng=np.random.default_rng(seed); t=ref['t']; fh=rng.uniform(band[0],band[1],3); ph=rng.uniform(0,2*np.pi,3); amp=np.asarray(amp_m)*rng.uniform(.85,1.15,3)
    ref['p']=ref['p']+np.c_[amp[0]*np.sin(2*np.pi*fh[0]*t+ph[0]),amp[1]*np.sin(2*np.pi*fh[1]*t+ph[1]),amp[2]*np.sin(2*np.pi*fh[2]*t+ph[2])]
    ref['excitation_frequency']=np.full(len(t),float(np.mean(fh)))
    return _limit_translation(ref,dt)

def add_chirp_micro_excitation(ref,seed,dt,f0=.6,f1=4.0,amp_m=(0.0045,0.0038,0.0032)):
    rng=np.random.default_rng(seed); t=ref['t']; T=max(float(t[-1]),dt); k=(f1-f0)/T; phase=2*np.pi*(f0*t+.5*k*t*t); ph=rng.uniform(0,2*np.pi,3); amp=np.asarray(amp_m)*rng.uniform(.9,1.1,3)
    ref['p']=ref['p']+np.c_[amp[0]*np.sin(phase+ph[0]),amp[1]*np.sin(phase+ph[1]),amp[2]*np.sin(phase+ph[2])]
    ref['excitation_frequency']=f0+k*t
    return _limit_translation(ref,dt)
