import numpy as np, warnings; warnings.filterwarnings('ignore')
from scipy.stats import norm
from scipy.interpolate import interp1d
# 1-D check of: T' >= 1 and KL(P||g)-KL(g||P) >= E[h - 1/h - 2 log h] >= 0, for random mixtures
y=np.linspace(-25,25,500001); dy=y[1]-y[0]; phi=norm.pdf(y)
rng=np.random.default_rng(10)
worst_h=9; worst_gap=9
for k in range(60):
    n=rng.integers(2,5); x=rng.normal(rng.normal(0,1.5),rng.choice([0.5,1,2.5]),n); pw=rng.dirichlet(np.ones(n))
    A=np.outer(y,x)-x**2/2; m=A.max(1); F=m+np.log(np.sum(pw*np.exp(A-m[:,None]),axis=1)); p=phi*np.exp(F)
    G=np.cumsum(p)*dy; G/=G[-1]
    zz=np.linspace(-6,6,6001); T=np.interp(norm.cdf(zz),G,y)        # Brenier map gamma -> P (monotone)
    h=np.gradient(T,zz); worst_h=min(worst_h,h.min())
    w=norm.pdf(zz); w/=w.sum()
    klPg=np.sum(p*F)*dy; klgP=-np.sum(phi*F)*dy
    bound=np.sum(w*(h-1/h-2*np.log(h)))
    worst_gap=min(worst_gap,(klPg-klgP)-bound)
print('min T\' =',worst_h,'   min [ (KL(P||g)-KL(g||P)) - E q(h) ] =',worst_gap)
