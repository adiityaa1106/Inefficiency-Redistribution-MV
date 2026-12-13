"""Section 5.3: would the committed allocator keep her contract?  Table (commit): re-optimised own share of
manager 1 and the cost ell(t,p) of keeping the time-0 contract, in the two markets of Section 5 (Table 3)."""
import numpy as np
from calib import markets, Surface, moments
from example import scale_for
from contracts import Pop, nu_opt, gain

def ell(P, nu_new, nu_old, target):
    g_new = gain(P, nu_new, target); g_old = gain(P, nu_old, target)
    return (g_new-g_old)/g_new if g_new > 1e-14 else np.nan

if __name__ == "__main__":
    P = Pop([0.2, 0.3, 0.4], [0.6, 0.5, 0.3], [2, 3, 4], thc=0.3)
    for mk in markets():
        S = Surface(mk); c0, v0 = S.at(0.0, mk["p0"]); s0 = c0/v0
        nu0 = nu_opt(P, s0*P.rbar)
        print(f"== {mk['name']}: s(0,p0)={s0:.3f}, time-0 contract {np.round(nu0,3)}")
        for t in (0.5, 1.0, 1.5):
            for p in (0.2, 0.5, 0.8):
                c, v = S.at(t, p); s = float(c/v); tgt = s*P.rbar; nu = nu_opt(P, tgt)
                print(f"t={t} p={p}  s={s:.3f}  nu={np.round(nu,3)}  ell={ell(P, nu, nu0, tgt):.2f}")
        # end of Section 5.3: gains in the units of Table 2 (bp per manager per year of horizon, gamma = gbar*(2,3,4))
        gbar = scale_for(mk, moments(mk)); Pc = Pop(P.lM, P.lV, gbar*P.g, thc=0.3); bp = 1e4/(Pc.N*mk["T"])
        c, v = S.at(1.5, 0.5); tgt = float(c/v)*Pc.rbar; nu = nu_opt(Pc, tgt)
        print(f"   gain available from (1.5,0.5): {float(v)/2*gain(Pc, nu, tgt)*bp:.3f} bp; kept by the time-0 contract:"
              f" {float(v)/2*gain(Pc, nu0, tgt)*bp:.3f} bp; gain at time 0: {float(v0)/2*gain(Pc, nu0, s0*Pc.rbar)*bp:.3f} bp")
