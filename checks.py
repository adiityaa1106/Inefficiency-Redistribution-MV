"""Numerical checks: Prop. 4.12 (two parts of the gap, sign of the best own shares, direction of reversals, ignoring learning),
the reach bound (Prop. 4.15), learning as risk aversion (Section 4.7), Lemma 4.3(d)."""
import numpy as np
from contracts import *
rng=np.random.default_rng(3); worst=0; bad_sign=0; n=0
for _ in range(20000):
    N=rng.integers(2,21); thc=rng.uniform(0.01,0.49); P=Pop(rng.uniform(0,1,N),rng.uniform(0,1,N),rng.uniform(1,5,N),thc)
    s=rng.uniform(0.05,1.0); t=s*P.rbar; nu=nu_opt(P,t)
    # Prop 4.12(i): the two parts of the gap
    E=P.D/P.b; Dc=P.D.sum()/(1-P.lV.mean()); assert np.allclose(P.r0-t,(E-Dc)/N+(1-s)*P.rbar)
    # Prop 4.12(ii): sign of the best own shares
    sg=np.sign(P.D*(P.r0-t)); m=P.D!=0; bad_sign+=np.sum(np.sign(np.round(nu[m],12))!=sg[m])
    # Prop 4.15(i): recovery bound, for the best contract and random contracts
    B=bound(P,t); Sset=m&(abs(P.r0-t)>1e-12)
    if B>1e-12 and Sset.any():
        rhs=2*P.tb/N*np.max(abs(P.D[Sset])/(P.b[Sset]*(P.b[Sset]-P.tb)*abs(P.r0[Sset]-t)))
        for nu_ in [nu, rng.uniform(-P.tb,P.tb,N)]:
            worst=max(worst,gain(P,nu_,t)/B-rhs); n+=1
print("sign mismatches:",bad_sign," max(recovery - reach bound):",worst,"over",n,"contracts (should be <=0)")
# Section 4.7: learning as risk aversion, same argmax as an allocator with nothing to learn and risk aversions gamma_i/s
P=Pop([0.2,0.3,0.4],[0.6,0.5,0.3],[2,3,4]); s=0.83
grid=np.linspace(-P.tb,P.tb,401)
for i in range(3):
    f1=[(P.rbar*s*P.rho(np.full(3,v))[i]/P.g[i]-0.5*P.g[i]*(P.rho(np.full(3,v))[i]/P.g[i])**2) for v in grid]
    f2=[(P.rbar*P.rho(np.full(3,v))[i]/P.g[i]-0.5*(P.g[i]/s)*(P.rho(np.full(3,v))[i]/P.g[i])**2) for v in grid]
    print("manager",i+1,"argmax partial:",round(grid[np.argmax(f1)],4),"argmax full-info with gamma/s:",round(grid[np.argmax(f2)],4),"nu_opt:",round(nu_opt(P,s*P.rbar)[i],4))
# Prop 4.12(ii), direction of reversals: Delta_i>0 only pooling->bonus, Delta_i<0 only bonus->pooling
rng=np.random.default_rng(9); bad=0; flips=0
for _ in range(20000):
    N=rng.integers(2,11); P=Pop(rng.uniform(0,1,N),rng.uniform(0,1,N),rng.uniform(1,5,N),0.3); s=rng.uniform(0.3,1)
    n1=nu_opt(P,P.rbar); ns=nu_opt(P,s*P.rbar)
    for i in range(N):
        if P.D[i]!=0 and n1[i]*ns[i]<0:
            flips+=1; thr=P.r0[i]/P.rbar
            bad+= not (s<thr<1); bad+= not ((P.D[i]>0 and n1[i]<0<ns[i]) or (P.D[i]<0 and ns[i]<0<n1[i]))
print("reversals:",flips," violations of (4.31) or of the direction rule:",bad)
# Prop 4.12(iii), ignoring learning: terms of the full-information contract judged under learning, and the all-reversed case
rng=np.random.default_rng(17); bad=0; allrev=0
for _ in range(20000):
    N=rng.integers(2,11); P=Pop(rng.uniform(0,1,N),rng.uniform(0,1,N),rng.uniform(1,5,N),rng.uniform(0.01,0.9)); s=rng.uniform(0.05,1)
    t=s*P.rbar; nf=nu_opt(P,P.rbar); x=P.rho(nf)-P.r0; z=t-P.r0; term=x*(2*z-x)/P.g
    for i in range(N):
        if abs(x[i])<1e-12: continue
        lo,hi=min(P.r0[i],P.rbar),max(P.r0[i],P.rbar); bad+= not (lo-1e-12<=P.rho(nf)[i]<=hi+1e-12)
        if P.r0[i]>P.rbar: bad+= term[i]<=0
        elif t<P.r0[i]<P.rbar: bad+= term[i]>=0
        else: bad+= (term[i]<0)!=(P.rho(nf)[i]-t>t-P.r0[i])
    m=P.D!=0
    if m.any() and np.all((s*P.rbar<P.r0[m])&(P.r0[m]<P.rbar)):
        allrev+=1; bad+= not (gain(P,nf,t)<0 and gain(P,nu_opt(P,t),t)>0)
print("Prop 4.12(iii): violations",bad," all-reversed populations",allrev)
# Lemma 4.3(d): inverse formula and sharp norm bound 1/(1-theta_c) for bonus-and-levy contracts; Prop 4.15(i) with caps up to 0.99
rng=np.random.default_rng(31); e1=e2=0; bad_lo=bad_hi=0; worst=-1
for _ in range(20000):
    N=rng.integers(2,15); th=rng.uniform(0.01,0.99); c=rng.uniform(-th,th,N)
    M=(np.eye(N)-np.ones((N,N))/N)@np.diag(c); D=np.diag(1+c); S=np.sum(1/(1+c))
    inv=np.linalg.inv(D)+np.outer(np.linalg.inv(D)@np.ones(N),c@np.linalg.inv(D))/S
    e1=max(e1,np.max(abs(inv@(np.eye(N)+M)-np.eye(N)))); e2=max(e2,abs(np.linalg.det(np.eye(N)+M)-np.prod(1+c)*S/N))
    nrm=np.linalg.norm(inv,2); bad_hi+= nrm>1/(1-th)+1e-9
    Mp=-th*(np.eye(N)-np.ones((N,N))/N); bad_lo+= abs(np.linalg.norm(np.linalg.inv(np.eye(N)+Mp),2)-1/(1-th))>1e-9
    P=Pop(rng.uniform(0,1,N),rng.uniform(0,1,N),rng.uniform(1,5,N),th); s=rng.uniform(0.3,1); t=s*P.rbar; B=bound(P,t)
    xbar=P.tb*abs(P.D)/(N*P.b*(P.b-P.tb)); rhs=2*np.sqrt(np.sum(xbar**2/P.g)/B)
    for nu_ in [nu_opt(P,t), rng.uniform(-P.tb,P.tb,N)]:
        worst=max(worst,gain(P,nu_,t)/B-rhs)
    assert np.all(xbar<=2*th/(N*(1-th))+1e-12)
print("Lemma 4.3(d): max inverse error",e1,"det error",e2,"violations of the bound 1/(1-theta_c)",bad_hi,"pooling-norm mismatches",bad_lo)
print("Prop 4.15(i) Cauchy-Schwarz bound: max(recovery - bound) =",worst,"(should be <= 0)")
