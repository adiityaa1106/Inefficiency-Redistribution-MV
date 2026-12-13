"""Fixed regime, exact (Gauss-Hermite) s in scaled time (Theta = 1); imported by validate.py and check_limits.py.
Run directly (~3 min) for the pointwise counterexample of Section 4.5 and a grid test of s <= 1 (Corollary 4.10).
Under P: x_u ~ p0 N(x0+u/2,u) + (1-p0) N(x0-u/2,u);  under Q: x_u ~ N(x0+(p*-1/2)u, u)."""
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
np.seterr(over="ignore")
Z, W = hermegauss(160); W = W/W.sum()
sig = lambda x: 1/(1+np.exp(-x))
def moments(u, p0, ps):
    x0 = np.log(p0/(1-p0)); su = np.sqrt(u)
    h = lambda c: ((sig(c+su*Z)-ps)**2) @ W
    return h(x0+(ps-0.5)*u), p0*h(x0+u/2) + (1-p0)*h(x0-u/2)      # (E^Q, E^P)
def s_exact(T, p0, ps, n=300):
    xg, wg = np.polynomial.legendre.leggauss(n); u = T/2*(xg+1); wu = T/2*wg
    EQ, EP = np.array([moments(ui,p0,ps) for ui in u]).T
    return (wu@EQ)/(wu@EP), (EQ/EP).max()
if __name__ == "__main__":
    # Section 4.5: the pointwise inequality E^Q psi(P_u)^2 <= E psi(P_u)^2 fails (fixed regime, p*=0.36, p=0.001, horizon 100)
    eq, ep = moments(100.0, 0.001, 0.36)
    print(f"pointwise ratio E^Q/E^P at horizon 100, p=0.001, p*=0.36: {eq/ep:.4f};  s over that horizon: {s_exact(100.0, 0.001, 0.36)[0]:.4f}")
    # Corollary 4.10 in the fixed regime: integrated s <= 1 on a grid
    worst_s = (-1, None)
    for ps in np.linspace(-1.0, 2.0, 31):
        for p0 in np.linspace(0.02, 0.98, 25):
            for T in np.geomspace(0.01, 200, 15):
                s = s_exact(T, p0, ps)[0]
                if s > worst_s[0]: worst_s = (s, (T, p0, ps))
    print("max integrated s on the grid (should be < 1):", worst_s)
