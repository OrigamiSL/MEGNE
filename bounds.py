"""Analytic replay of the finite-order response bound."""
import numpy as np
from scipy.special import gammaln

def basis(u, a, rho, p):
    u=np.asarray(u,float)
    value=np.exp(-a*u[...,None]+np.arange(p)*np.log(np.maximum(rho*u[...,None],np.finfo(float).tiny))-gammaln(np.arange(p)+1))
    value=np.where(u[...,None]==0,np.eye(1,p,0).reshape((1,)*u.ndim+(p,)),value)
    return value


def summary(v):
    v=np.asarray(v,float)
    return dict(mean=float(v.mean()),p95=float(np.quantile(v,.95)),maximum=float(v.max()))


def interval_certificate(days, when, kappas, initial_kappa, a, rho):
    """Strict upper enclosure on every continuous-time interval.

    For j>=1, phi_j(u)=exp(-a*u)*(rho*u)^j/j! increases until
    u=j/a and then decreases. Its exact interval maximum is attained at
    clip(j/a,L,U). Event/observation times define the intervals; a final
    half-infinite interval covers the remaining tail of the fixed event set.
    """
    edges=np.unique(np.r_[days,when,0.])
    left=edges;right=np.r_[edges[1:],np.inf]
    p=len(initial_kappa);j=np.arange(p)
    lo=np.maximum(left[:,None]-when[None,:],0)
    hi=np.maximum(right[:,None]-when[None,:],0)
    peak=np.clip((j/a)[None,None,:],lo[...,None],hi[...,None])
    phi=np.exp(-a*peak+j*np.log(np.maximum(rho*peak,np.finfo(float).tiny))-gammaln(j+1))
    phi=np.where((peak==0)&(j>0),0.,phi)
    active=left[:,None]>=when[None,:]
    by_degree=(phi*np.abs(kappas)[None,:,:]*active[...,None]).sum(1)
    initial_peak=np.clip((j/a)[None,:],left[:,None],right[:,None])
    iphi=np.exp(-a*initial_peak+j*np.log(np.maximum(rho*initial_peak,np.finfo(float).tiny))-gammaln(j+1))
    iphi=np.where((initial_peak==0)&(j>0),0.,iphi)
    by_degree+=iphi*np.abs(initial_kappa)
    return left,right,by_degree
