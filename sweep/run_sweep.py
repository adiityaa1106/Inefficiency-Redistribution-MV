"""The main sweep, both regimes (~5-8 min).  For each case: max/min of s and where they occur,
and the share of beliefs at which s is not monotone in the horizon (Section 5.1).  Saves results to sweep_results.npz."""
import numpy as np, os, time, itertools
from s_solver import solve, at_p
HERE = os.path.dirname(os.path.abspath(__file__)); P = np.linspace(0.01,0.99,99)
def run(cases, Hmax, label):
    t0=time.time(); best=(-1,None); worst=(9,None); nm=tot=0; rows=[]
    for ps,q1,q2 in cases:
        H,x,c,v = solve(ps,Hmax,q1,q2,store=int(4*Hmax)); C=at_p(x,c,P)[1:]; V=at_p(x,v,P)[1:]; Hs=H[1:]; s=C/V
        k,j=np.unravel_index(np.argmax(s),s.shape)
        if s[k,j]>best[0]: best=(s[k,j],dict(p_star=ps,q1=q1,q2=q2,H=Hs[k],p=P[j]))
        k,j=np.unravel_index(np.argmin(s),s.shape)
        if s[k,j]<worst[0]: worst=(s[k,j],dict(p_star=ps,q1=q1,q2=q2,H=Hs[k],p=P[j]))
        nm+=np.sum(np.any(np.diff(s,axis=0)>1e-4,axis=0)); tot+=s.shape[1]
        rows.append((ps,q1,q2,s.min(),s.max()))
    print(f"{label}: {len(cases)} cases, horizons {Hs[0]:.2f}..{Hs[-1]:.0f}, beliefs .01-.99   ({time.time()-t0:.0f}s)")
    print(f"   max s = {best[0]:.5f} at {best[1]}")
    print(f"   min s = {worst[0]:.5f} at {worst[1]}")
    print(f"   share of (case, belief) with s not monotone in the horizon: {nm/tot:.3f}")
    return np.array(rows)
PS=np.round(np.arange(-1.0,2.0001,0.05),3)
fixed=run([(ps,0.0,0.0) for ps in PS],100.0,"FIXED")
PSs=np.round(np.arange(-0.5,1.5001,0.1),3); Q=[0.02,0.1,0.5,2.0,10.0]
sw=run(list(itertools.product(PSs,Q,Q)),50.0,"SWITCHING")
np.savez(os.path.join(HERE,"sweep_results.npz"),fixed=fixed,switching=sw)
