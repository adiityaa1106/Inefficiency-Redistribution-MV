"""Checks Proposition 4.9(iii) near maturity (PDE) and 4.9(iv) long horizon (exact fixed-regime formula) (~1 min)."""
import numpy as np
from s_solver import solve, at_p
from fixed_exact import s_exact
print("Near maturity: s(H,p) vs 1 - p(1-p) H   (H = Theta^2 (T-t))")
for ps,q1,q2 in [(0.375,0,0),(0.1,0,0),(0.375,1.5,0.5),(-0.4,0,0)]:
    H,x,c,v=solve(ps,0.2,q1,q2,Nt=4000,store=200)
    for Hq in [0.02,0.05]:
        k=np.argmin(abs(H-Hq))
        for p0 in [0.2,0.7]:
            s=(at_p(x,c,[p0])/at_p(x,v,[p0]))[k,0]
            print(f"  p*={ps:5.2f} q~=({q1},{q2}) H={H[k]:.3f} p={p0:.2f}: s={s:.5f}  1-p(1-p)H={1-p0*(1-p0)*H[k]:.5f}")
print("Long horizon, fixed regime (exact formula): s(H) vs limit min(p*,1-p*)^2/(p0(1-p*)^2+(1-p0)p*^2)")
for ps in [0.1,0.3,0.45,-0.5]:
    for p0 in [0.2,0.8]:
        lim=min(ps**2,(1-ps)**2)/(p0*(1-ps)**2+(1-p0)*ps**2)
        vals=" ".join(f"{s_exact(Hq,p0,ps,n=600)[0]:.4f}" for Hq in [100,1000,10000])
        print(f"  p*={ps:5.2f} p0={p0}: s at H=100,1000,10000: {vals}   limit={lim:.4f}")
