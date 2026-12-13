"""Check the PDE solver against the exact fixed-regime formula, including extreme beliefs and long horizons (~1 min)."""
import numpy as np
from s_solver import solve, at_p
from fixed_exact import s_exact
P0 = np.array([0.01,0.05,0.2,0.5,0.8,0.95,0.99]); worst = 0
for ps in [-1.0,0.0,0.1,0.375,0.5,0.9,1.5]:
    H,x,c,v = solve(ps, 100.0, store=400); errs=[]
    C = at_p(x,c,P0); V = at_p(x,v,P0)
    for Hq in [0.25,1.0,10.0,100.0]:
        k = np.argmin(abs(H-Hq))
        for j,p0 in enumerate(P0): errs.append(abs(C[k,j]/V[k,j]-s_exact(H[k],p0,ps)[0]))
    worst = max(worst,max(errs)); print(f"p*={ps:5.2f}: max |s_PDE - s_exact| = {max(errs):.1e}")
print(f"overall: {worst:.1e}  (beliefs 0.01-0.99, horizons 0.25-100)")
