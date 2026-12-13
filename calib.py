"""Market layer for Section 5: the two markets, and for each of them s, m_R, v_R, the variance Lambda of the
state-price density dQ/dP on F^S_T (Proposition 4.16), the Nash trading per unit of effective risk tolerance phi(0,p0),
and Monte Carlo checks with standard errors.  Imported by the other scripts; `python calib.py` prints Table 1 and the solver values of Appendix C.

A market is a dict with keys e1=mu1-r, e2=mu2-r (excess drifts), sig, q1, q2 (0,0 = fixed regime), p0, T, r.
Scaled variables (s_solver.py): Theta=(mu1-mu2)/sig, p*=-e2/(e1-e2), tau=Theta^2 t, x=logit p."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
from s_solver import solve, at_p, sig as sgm, _op

def scaled(mk):
    Th = (mk["e1"]-mk["e2"])/mk["sig"]; return Th, -mk["e2"]/(mk["e1"]-mk["e2"]), mk["q1"]/Th**2, mk["q2"]/Th**2

def grid_args(mk, dx=0.05):
    Th, ps, q1, q2 = scaled(mk); H = Th**2*mk["T"]
    return ps, H, q1, q2, dict(Nt=int(max(4000, 60*H)), dx=dx)

def moments(mk, dx=0.05):
    """s, m_R, v_R at (0,p0) and phi(0,p0) = psi/sigma^2 - (Theta/sigma) d_x m  (eq. HS-pi with d_p = d_x/(p(1-p)))."""
    ps, H, q1, q2, kw = grid_args(mk, dx)
    Hs, x, c, v = solve(ps, H, q1, q2, **kw)
    p0 = mk["p0"]; x0 = np.log(p0/(1-p0))
    m = np.interp(x0, x, c[-1]); vv = np.interp(x0, x, v[-1])
    dm = np.interp(x0, x, np.gradient(c[-1], x))
    Th = scaled(mk)[0]; psi = mk["e2"]+(mk["e1"]-mk["e2"])*p0
    phi = psi/mk["sig"]**2 - Th/mk["sig"]*dm
    return dict(s=m/vv, mR=m, vR=vv, phi=phi, psi=psi)

def Lam(mk, dx=0.05):
    """Lambda = E[(dQ/dP)^2]-1.  u(H,x)=E[Z^2] solves d_H u = b u_x + u_xx/2 + (sig(x)-p*)^2 u, u(0)=1, with the
    drift of the log-odds under the measure with Radon-Nikodym density Z^2/E[Z^2]-type tilt: b = eta~ + 2p* - sig(x) - 1/2.
    Solved for w = log u (to avoid overflow) by Crank-Nicolson on the linear equation for u scaled by exp(-k H)."""
    ps, H, q1, q2, kw = grid_args(mk, dx)
    L = 40.0; x = np.arange(-L, L+dx/2, dx); s_ = sgm(x)
    with np.errstate(over="ignore"):
        eta = q2*(1+np.exp(-x)) - q1*(1+np.exp(x)) if (q1 > 0 or q2 > 0) else 0*x
    b = eta + 2*ps - s_ - 0.5; src = (s_-ps)**2
    Nt = kw["Nt"]; dt = H/Nt; A = _op(x, b) + sp.diags(src); I = sp.identity(len(x), format="csc")
    ie = spla.splu((I-dt*A).tocsc()); cn = spla.splu((I-0.5*dt*A).tocsc()); B = (I+0.5*dt*A).tocsr()
    u = np.ones(len(x)); logscale = 0.0
    for n in range(1, Nt+1):
        u = ie.solve(u) if n <= 4 else cn.solve(B@u)
        mx = u.max(); u /= mx; logscale += np.log(mx)
    x0 = np.log(mk["p0"]/(1-mk["p0"]))
    return float(np.exp(np.log(np.interp(x0, x, u)) + logscale) - 1)

def fixed_quadrature(mk, n=4001):
    """Exact formulas in the fixed regime (Gauss-Hermite in W^Q_T ~ N(0,T)):
       dP/dQ on F^S_T = p0 L1 + (1-p0) L2,  L_k = exp(th_k w - th_k^2 T/2),  th_k = e_k/sigma;
       Lambda = E^Q[1/(p0 L1+(1-p0)L2)] - 1.  v_R and m_R by quadrature in time of E[psi(P_u)^2], E^Q[psi(P_u)^2],
       with P_u = p0 L1(u)/(p0 L1(u)+(1-p0) L2(u)) and W_u ~ N(0,u) under Q, mixture under P."""
    th1, th2 = mk["e1"]/mk["sig"], mk["e2"]/mk["sig"]; p0, T = mk["p0"], mk["T"]
    z, w = np.polynomial.hermite_e.hermegauss(200); w = w/w.sum()
    def EQ(f, u):
        W = np.sqrt(u)*z; L1 = np.exp(th1*W-th1**2*u/2); L2 = np.exp(th2*W-th2**2*u/2); return np.sum(w*f(L1, L2))
    psi2 = lambda L1, L2: (th2+(th1-th2)*p0*L1/(p0*L1+(1-p0)*L2))**2
    us = np.linspace(0, T, 801)[1:]; us = np.r_[1e-9, us]
    mQ = np.trapezoid([EQ(psi2, u) for u in us], us)
    vP = np.trapezoid([EQ(lambda L1, L2: psi2(L1, L2)*(p0*L1+(1-p0)*L2), u) for u in us], us)
    Lm = EQ(lambda L1, L2: 1/(p0*L1+(1-p0)*L2), T) - 1
    return dict(mR=mQ, vR=vP, s=mQ/vP, Lam=Lm)

def simulate(mk, n_paths, dt, measure="P", seed=0, record=None):
    """Exact-prediction-plus-Bayes-update scheme on a grid of step dt: the regime is simulated exactly; over each step
    the log excess return is N((e_k - sig^2/2) dt, sig^2 dt) under P in regime k (N(-sig^2/2 dt, sig^2 dt) under Q);
    the belief is predicted with the exact transition matrix of the chain and updated by Bayes' rule.
    Returns sample of int psi^2/sig^2 du (left sums), log Z_T if measure='Q', and recorded beliefs."""
    rng = np.random.default_rng(seed); e1, e2, sg, q1, q2, T = (mk[k] for k in ("e1", "e2", "sig", "q1", "q2", "T"))
    lam = q1+q2; n = int(round(T/dt)); p = np.full(n_paths, mk["p0"])
    if lam > 0:
        pi1 = q2/lam; dec = np.exp(-lam*dt); P11 = pi1+(1-pi1)*dec; P21 = pi1*(1-dec)
    reg = rng.random(n_paths) < mk["p0"]                 # True = regime 1
    I = np.zeros(n_paths); logZ = np.zeros(n_paths); rec = {}
    for k in range(n):
        if record is not None and k in record: rec[k] = p.copy()
        if lam > 0:
            p = p*P11+(1-p)*P21                          # prediction
            u = rng.random(n_paths); reg = np.where(reg, u < P11, u < P21)
        psi = e2+(e1-e2)*p
        I += psi**2/sg**2*dt
        dW = rng.standard_normal(n_paths)*np.sqrt(dt)
        if measure == "P": y = np.where(reg, e1, e2)*dt + sg*dW
        else:              y = sg*dW                     # under Q the excess drift is 0 (W = W^Q)
        if measure == "Q": logZ += -psi/sg*dW + 0.5*psi**2/sg**2*dt
        # Bayes update with the Gaussian likelihood of the excess return y (the -sig^2/2 dt term cancels in the ratio)
        l1 = -(y-e1*dt)**2/(2*sg**2*dt); l2 = -(y-e2*dt)**2/(2*sg**2*dt)
        p = 1/(1+(1-p)/p*np.exp(np.clip(l2-l1, -700, 700)))
        p = np.clip(p, 1e-300, 1-1e-16)
    if record is not None and n in record: rec[n] = p.copy()
    return I, logZ, rec

def mc_check(mk, n_paths=20000, dt=None, seed=1):
    Th = scaled(mk)[0]; dt = dt or min(1e-3, 0.01/Th**2)
    IP, _, _ = simulate(mk, n_paths, dt, "P", seed)
    IQ, lZ, _ = simulate(mk, n_paths, dt, "Q", seed+1)
    se = lambda a: a.std(ddof=1)/np.sqrt(len(a))
    Zq = np.exp(lZ)                                       # E^Q[Z] = E[Z^2]
    return dict(vR=(IP.mean(), se(IP)), mR=(IQ.mean(), se(IQ)), EZ2=(Zq.mean(), se(Zq)), dt=dt)

def nash_positions(P, mk, phi):
    """pi^N(0,p0) = e^{-rT} H^{-1} kappa phi, in units of a manager's initial wealth (normalised to 1)."""
    N = P.N; H = np.eye(N)-np.outer(P.lV/N, np.ones(N)); kap = P.r0/P.g
    return np.exp(-mk["r"]*mk["T"])*np.linalg.solve(H, kap*phi)

def markets():
    """The two markets of Section 5: business cycle and fixed regime (T=2)."""
    bc = dict(name="business cycle", e1=0.10, e2=-0.06, sig=0.2, q1=0.2, q2=1.0, p0=5/6, T=2.0, r=0.02)
    fx = dict(name="fixed", e1=0.10, e2=-0.06, sig=0.2, q1=0.0, q2=0.0, p0=5/6, T=2.0, r=0.02)
    return bc, fx

class Surface:
    """m and v as functions of (t,p), for Figure 1: s(t,p) = m/v."""
    def __init__(self, mk):
        ps, H, q1, q2, kw = grid_args(mk); kw["store"] = 400
        self.Hs, self.x, self.c, self.v = solve(ps, H, q1, q2, **kw); self.Th2 = scaled(mk)[0]**2; self.T = mk["T"]
    def at(self, t, p):
        h = self.Th2*(self.T-t); k = np.searchsorted(self.Hs, h); k = min(max(k, 1), len(self.Hs)-1)
        w = (h-self.Hs[k-1])/(self.Hs[k]-self.Hs[k-1]); xp = np.log(p/(1-p))
        c = (1-w)*np.interp(xp, self.x, self.c[k-1])+w*np.interp(xp, self.x, self.c[k])
        v = (1-w)*np.interp(xp, self.x, self.v[k-1])+w*np.interp(xp, self.x, self.v[k])
        return c, v

if __name__ == "__main__":
    from contracts import Pop
    P = Pop([0.2, 0.3, 0.4], [0.6, 0.5, 0.3], [2, 3, 4])
    for mk in markets():
        mo = moments(mk); Th, ps, _, _ = scaled(mk)
        print(f"\n{mk['name']}: Theta={Th:.3f} p*={ps:.3f} p0={mk['p0']:.3f} Theta^2 T={Th**2*mk['T']:.2f}")
        print(f"  s={mo['s']:.4f} m_R={mo['mR']:.4f} v_R={mo['vR']:.4f}"
              f"  psi(p0)={mo['psi']:.4f} phi(0,p0)={mo['phi']:.3f}  myopic psi/sig^2={mo['psi']/mk['sig']**2:.3f}")
        pos = nash_positions(P, mk, mo["phi"]); gbar = pos.mean()   # gamma = gbar*(2,3,4) makes the average holding 1
        print(f"  risk-aversion scale gbar={gbar:.3f}; Nash positions at gamma = gbar*(2,3,4) (Table 1):", np.round(pos/gbar, 3))
        print(f"  solver 1+Lambda={1+Lam(mk):.4f}   (Appendix C, Table 4)")
        if mk["q1"] == 0:   # Appendix C: solver against the exact fixed-regime quadrature
            print("  quadrature:", {k: round(float(v), 5) for k, v in fixed_quadrature(mk).items()})
