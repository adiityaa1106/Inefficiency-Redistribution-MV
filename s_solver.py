"""PDE solver for s in LOG-ODDS coordinates (imported by the other scripts; not run directly).
Scaled time tau = Theta^2 t;  x = log(p/(1-p));  q~k = qk/Theta^2;  sig(x) = 1/(1+e^-x).
In x the belief has unit volatility, so a uniform x-grid resolves beliefs exponentially close to 0 or 1
(a uniform p-grid does not, which matters at long horizons).  Drifts:
   under P :  b_P(x) = q~2(1+e^-x) - q~1(1+e^x) + sig(x) - 1/2
   under Q :  b_Q(x) = q~2(1+e^-x) - q~1(1+e^x) + p*     - 1/2
c(H,x) = E^Q int_0^H (sig(X)-p*)^2 dtau,  v(H,x) = E^P int_0^H (sig(X)-p*)^2 dtau  solve
   d_H f = b f_x + 0.5 f_xx + (sig(x)-p*)^2,  f(0,.) = 0,  f_x = 0 at x = -L, L.
s(H,p) = c/v at x = logit p.  Crank-Nicolson (Rannacher start); central differences where monotone, upwind otherwise."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
np.seterr(divide="ignore", invalid="ignore", over="ignore")
sig = lambda x: 1/(1+np.exp(-x))

def _op(x, b):
    h = x[1]-x[0]; D = np.full_like(x, 0.5/h**2)
    cen = np.abs(b)/(2*h) <= D
    bp = np.where(cen,0,np.maximum(b,0)/h); bm = np.where(cen,0,np.maximum(-b,0)/h); bc = np.where(cen,b/(2*h),0)
    lo = D+bm-bc; di = -(2*D+bp+bm); up = D+bp+bc
    # Neumann f_x = 0 at both ends (ghost point = neighbour)
    up0 = up[0]+lo[0]; loN = lo[-1]+up[-1]
    upper = up[:-1].copy(); upper[0] = up0
    lower = lo[1:].copy();  lower[-1] = loN
    return sp.diags([lower, di, upper], [-1,0,1], format="csc")

def solve(ps, Hmax, q1=0.0, q2=0.0, L=None, dx=0.05, Nt=None, store=200):
    """Returns H (scaled horizons, increasing), x-grid, c, v (arrays len(H) x len(x)).  Use at_p() to read off at beliefs p."""
    if L is None: L = 40.0 if (q1>0 or q2>0) else max(40.0, 0.5*Hmax + 6*np.sqrt(Hmax) + 10)
    if Nt is None: Nt = int(max(2000, 80*Hmax))
    x = np.arange(-L, L+dx/2, dx); s_ = sig(x)
    with np.errstate(over="ignore"):
        eta = q2*(1+np.exp(-x)) - q1*(1+np.exp(x)) if (q1>0 or q2>0) else 0*x
    src = (s_-ps)**2; dt = Hmax/Nt; I = sp.identity(len(x), format="csc"); out = {}
    for name, b in (("c", eta+ps-0.5), ("v", eta+s_-0.5)):
        A = _op(x, b); ie = spla.splu((I-dt*A).tocsc()); cn = spla.splu((I-0.5*dt*A).tocsc()); B = (I+0.5*dt*A).tocsr()
        f = np.zeros(len(x)); Hs=[0.0]; fs=[f.copy()]; every=max(1,Nt//store)
        for n in range(1,Nt+1):
            f = ie.solve(f+dt*src) if n<=4 else cn.solve(B@f+dt*src)
            if n%every==0: Hs.append(n*dt); fs.append(f.copy())
        out[name] = np.array(fs)
    return np.array(Hs), x, out["c"], out["v"]

def at_p(x, F, p):
    """Interpolate rows of F (len(H) x len(x)) at beliefs p (array)."""
    xp = np.log(np.asarray(p)/(1-np.asarray(p)))
    return np.array([np.interp(xp, x, row) for row in F])
