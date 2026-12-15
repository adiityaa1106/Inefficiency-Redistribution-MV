"""Calibrated N=3 example of Section 5.2 (Table 2) in the two markets of Section 5: the risk-aversion scale, the
best own shares (Theorem D) and the full-information own shares, the value of the best contract and of the
full-information contract used under learning (Proposition 4.12(iii)), the reach bounds against the distances to the
target (Proposition 4.15(i)), the ten-year business-cycle horizon of Section 5.2, and the common trading factor
phi(0,p0) across horizons quoted at the start of Section 5.  All values in bp of a manager's initial wealth per
manager per year: (criterion units)/(N T) * 1e4."""
import numpy as np
from contracts import Pop, nu_opt, gain, bound
from calib import Lam, markets, moments, nash_positions

LM, LV, G0 = [0.2, 0.3, 0.4], [0.6, 0.5, 0.3], np.array([2., 3., 4.])

def scale_for(mk, mo):
    """c such that with gamma = c*(2,3,4) the average Nash holding at t=0 is 1 (100% of initial wealth)."""
    return nash_positions(Pop(LM, LV, G0), mk, mo["phi"]).mean()

def analyse(mk, thc=0.3, mo=None, verbose=True):
    mo = mo or moments(mk); c = scale_for(mk, mo)
    P = Pop(LM, LV, c*G0, thc); N, T = P.N, mk["T"]; bp = 1e4/(N*T)
    s, vR = mo["s"], mo["vR"]; t = s*P.rbar
    nu = nu_opt(P, t); nufull = nu_opt(P, P.rbar)
    G = vR/2*gain(P, nu, t)*bp; Gfull = vR/2*gain(P, nufull, t)*bp
    tb = (1-1/N)*thc; Delta = N*(P.a - P.b)          # a_i - b_i = Delta_i/N
    xi = tb*np.abs(Delta)/(N*P.b*(P.b-tb))           # reach bound of Proposition 4.15(i)
    if verbose:
        print(f"\n== {mk['name']}, T={T} (cap {thc}): gamma={np.round(P.g,2)}")
        print(f"   s={s:.3f}  (1-s) rho_bar={(1-s)*P.rbar:.3f}  target={t:.3f}  rho(0)={np.round(P.r0,3)}"
              f"  thresholds rho_i(0)/rho_bar={np.round(P.r0/P.rbar,3)}")
        print("   best own shares", np.round(nu, 3), "  full-information own shares", np.round(nufull, 3))
        print(f"   value of the best contract {G:.2f} bp;  full-information contract used under learning {Gfull:.2f} bp"
              f" ({100*Gfull/G:.0f}% of the best)")
        print("   reach xi_bar", np.round(xi, 3), "  distances |rho_i(0)-target|", np.round(np.abs(P.r0-t), 2))
        if T == 2:   # Section 5.2, "What it is worth": rescaling bound (sharing-bound), whole inefficiency (Prop. 4.16)
            resc = vR/2*bound(P, t)*bp
            beyond = P.rbar**2/2*(Lam(mk) - s*s*vR)*np.sum(1/P.g)*bp
            short = vR/2*(P.rho(nu)-t)**2/P.g*bp           # what the best contract leaves, manager by manager
            print(f"   rescaling bound {resc:.2f} bp (best contract recovers {100*G/resc:.0f}%);"
                  f" left by manager {np.round(short, 2)};  beyond rescaling {beyond:.1f} bp;"
                  f"  whole inefficiency {resc+beyond:.1f} bp")
    return dict(s=s, nu=nu, nufull=nufull, G=G, Gfull=Gfull, xi=xi)

if __name__ == "__main__":
    bc, fx = markets()
    for mk in (bc, fx):
        analyse(mk, 0.3)
    m10 = dict(bc); m10["T"] = 10
    analyse(m10, 0.3)                                # Section 5.2: s = 0.883 < 0.889, bonus for manager 1
    print("\nphi(0,p0) across horizons (start of Section 5):")
    for mk in (bc, fx):
        for T in (1, 2, 5, 10):
            m = dict(mk); m["T"] = T
            print(f"   {mk['name']:14s} T={T:2d}  phi(0,p0)={moments(m)['phi']:.3f}")
