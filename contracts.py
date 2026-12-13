"""Closed-form contract formulas (Theorems B and D; per-manager targets as in Remark 4.11). Imported by the other scripts."""
import numpy as np

class Pop:
    def __init__(s, lM, lV, g, thc=0.3):
        s.lM=np.asarray(lM,float); s.lV=np.asarray(lV,float); s.g=np.asarray(g,float); s.N=len(s.g)
        s.a=1-s.lM/s.N; s.b=1-s.lV/s.N; s.D=s.lV-s.lM; s.thc=thc; s.tb=(1-1/s.N)*thc
        s.rbar=(1-s.lM.mean())/(1-s.lV.mean()); s.r0=s.a/s.b
    def rho(s,nu): return (s.a+nu)/(s.b+nu)

def nu_opt(P, target):
    """Theorem D, eq (m-opt), for a scalar target or a per-manager vector of targets."""
    t=np.broadcast_to(np.asarray(target,float),(P.N,))
    out=np.zeros(P.N)
    for i in range(P.N):
        if P.D[i]==0: out[i]=0.0
        elif np.isinf(t[i]): out[i]= -P.tb if P.D[i]>0 else P.tb      # target +inf (risk-neutral limit)
        elif (t[i]-1)*P.D[i]>0: out[i]=min(P.tb,max(-P.tb,(P.a[i]-t[i]*P.b[i])/(t[i]-1)))
        else: out[i]=P.tb
    return out

def gain(P, nu, target, w=None):
    """Bracket sum of (Phi-sharing) divided by v_R/2:  sum_i w_i[(rho_i(0)-t_i)^2-(rho_i(nu_i)-t_i)^2], w_i = 1/gamma_i by default."""
    t=np.broadcast_to(np.asarray(target,float),(P.N,)); w=1/P.g if w is None else w
    return np.sum(w*((P.r0-t)**2-(P.rho(nu)-t)**2))

def bound(P, target):
    t=np.broadcast_to(np.asarray(target,float),(P.N,)); return np.sum((P.r0-t)**2/P.g)
