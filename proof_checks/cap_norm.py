import numpy as np
rng=np.random.default_rng(3); worst=0
for it in range(20000):
    N=rng.integers(2,12); th=rng.uniform(0.01,0.99)
    c=rng.choice([-th,th],N) if rng.random()<0.5 else rng.uniform(-th,th,N)
    M=(np.eye(N)-np.ones((N,N))/N)@np.diag(c)
    nrm=np.linalg.norm(np.linalg.inv(np.eye(N)+M),2)
    worst=max(worst,nrm*(1-th))
print('max ||(I+M)^-1||*(1-theta) =',worst)
