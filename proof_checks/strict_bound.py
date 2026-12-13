import numpy as np
from scipy.stats import norm
y=np.linspace(-20,20,400001); dy=y[1]-y[0]; g=norm.pdf(y)
rng=np.random.default_rng(5); worst=np.inf
w=lambda h: h-1/h-2*np.log(h)
for it in range(500):
    a=rng.uniform(0.05,0.99); k=rng.integers(2,5)
    z=rng.uniform(-a,a,k); pw=rng.dirichlet(np.ones(k))
    A=np.outer(y,z)-z**2/2; m=A.max(1); U=m+np.log((pw*np.exp(A-m[:,None])).sum(1))
    p=g*np.exp(U)
    D=(p*U).sum()*dy+(g*U).sum()*dy
    v=(pw*z**2).sum()-(pw*z).sum()**2; L=(1-a**2)**-0.5
    bound=w(1+v/(L+1))
    worst=min(worst,D/bound if bound>0 else np.inf)
print("min D/bound over 500 mixtures (should be >= 1):",worst)
