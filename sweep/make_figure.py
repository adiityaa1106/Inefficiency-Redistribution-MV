"""Makes fig_s_sweep.pdf (the figure for the paper) in this folder, and prints the check in its caption (~5 s)."""
import numpy as np, os, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from s_solver import solve, at_p
HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#888","axes.labelcolor":"#333","xtick.color":"#555","ytick.color":"#555"})
blues=["#84b9f3","#257de0","#0e3d7e"]; P0=[0.2,0.5,0.8]
cases=[("fixed, $p^*=0.1$",0.1,0,0),("fixed, $p^*=0.375$",0.375,0,0),("fixed, $p^*=0.5$",0.5,0,0),
       ("switching, $p^*=0.375$, $q_k=\\Theta^2$",0.375,1.0,1.0)]
fig,ax=plt.subplots(1,4,figsize=(11,2.9),sharey=True)
for a,(title,ps,q1,q2) in zip(ax,cases):
    H,x,c,v=solve(ps,50.0,q1,q2,Nt=8000,store=2000); s=at_p(x,c,P0)/at_p(x,v,P0)
    for j,(col,p0) in enumerate(zip(blues,P0)): a.plot(H[1:],s[1:,j],color=col,lw=2,label=f"$p_0={p0}$")
    if (ps,q1,q2)==(0.5,0,0):   # caption of Figure 2: third panel
      m=H[1:]>=0.03; d=s[1:][m]
      print(f"p*=0.5 panel: max|s(p0=0.2)-s(p0=0.8)| = {abs(d[:,0]-d[:,2]).max():.1e};  max|s(p0=0.5)-s(p0=0.2)| = {abs(d[:,1]-d[:,0]).max():.3f}")
    a.axhline(1,color="#999",lw=1,ls="--"); a.set_xscale("log"); a.set_xlim(0.03,50); a.set_ylim(0,1.05)
    a.set_title(title,fontsize=9,color="#333"); a.set_xlabel(r"learning horizon $\Theta^2T$"); a.grid(alpha=0.25,lw=0.5)
ax[0].set_ylabel(r"$s$"); ax[-1].legend(frameon=False,loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(HERE,"fig_s_sweep.pdf")); fig.savefig(os.path.join(HERE,"fig_s_sweep.png"),dpi=110)
print("saved fig_s_sweep.pdf")
