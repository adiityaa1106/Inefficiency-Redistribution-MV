"""Optional (~1 min): Theorem C(i) on random one-dimensional Gaussian location mixtures.
P = N(0,1) * A with A discrete; checks KL(P||G) - KL(G||P) >= 0 (equality only for a point mass)."""
import numpy as np
from scipy.special import logsumexp
y=np.linspace(-40,40,80001); dy=y[1]-y[0]; g=np.exp(-y**2/2)/np.sqrt(2*np.pi)
rng=np.random.default_rng(0); worst=np.inf
for _ in range(2000):
    k=rng.integers(2,6); z=rng.normal(0,rng.uniform(0.2,4),k); w=rng.dirichlet(np.ones(k)*rng.uniform(0.2,3))
    U=logsumexp(np.log(w)[None,:]+np.outer(y,z)-z**2/2,axis=1)   # log dP/dG
    p=g*np.exp(U)
    D=(p*U).sum()*dy+(g*U).sum()*dy
    worst=min(worst,D)
print("min [KL(P||G)-KL(G||P)] over 2000 random mixtures (should be >= 0):",worst)
