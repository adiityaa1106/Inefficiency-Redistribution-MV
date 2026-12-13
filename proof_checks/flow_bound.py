# Lemma B.3(a): |Theta d_x u| <= 2||f|| e^{Theta^2 T/4} sqrt(T-t), u(t,x)=E int_t^T f(X_v)dv,
# dX = a(X)dt + Theta dW (log-odds of the belief under P); implicit upwind scheme; f bounded, discontinuous.
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu
for Th,q1,q2,T in [(1.0,0.2,1.0,2.0),(2.0,0.2,1.0,2.0),(0.5,1.0,0.3,5.0),(3.0,0.0,0.0,1.0),(1.0,0.2,1.0,0.05)]:
    x=np.linspace(-12,12,4801); dx=x[1]-x[0]; p=1/(1+np.exp(-x))
    a=q2*(1+np.exp(-x))-q1*(1+np.exp(x))+Th**2*(p-0.5)
    f=np.where(x>0.3,1.0,-1.0)*np.where(np.abs(x-1)<0.5,0.2,1.0)
    D=0.5*Th**2/dx**2; ap=np.maximum(a,0)/dx; am=np.maximum(-a,0)/dx
    lo=D+am; hi=D+ap; mid=-(2*D+ap+am)
    lo[0]=0; hi[-1]=0; mid[0]=-(D+ap[0]); mid[-1]=-(D+am[-1])   # reflecting ends
    Lmat=diags([lo[1:],mid,hi[:-1]],[-1,0,1],format='csc')
    n=2000; dt=T/n; A=splu((diags([np.ones_like(x)],[0])-dt*Lmat).tocsc())
    u=np.zeros_like(x); worst=0
    for k in range(n):
        u=A.solve(u+dt*f); tau=(k+1)*dt
        g=Th*np.abs(np.diff(u))/dx; bound=2*np.exp(Th**2*T/4)*np.sqrt(tau)
        worst=max(worst,g[400:-400].max()/bound)
    print(f"Theta={Th} q1={q1} q2={q2} T={T}: max |Theta u_x| / bound = {worst:.3f}")
