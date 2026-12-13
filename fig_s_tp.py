"""Figure 1: s(t,p) of the Nash trading from a fresh start at (t,p), for t = 0, 0.5, 1, 1.5, 1.9,
in the fixed-regime and business-cycle markets of Section 5."""
import os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
from calib import markets, Surface
bc, fx = markets()
ps = np.linspace(0.005, 0.995, 397); ts = [0, 0.5, 1.0, 1.5, 1.9]
cols = ["#1f3b73", "#2f6db5", "#4f9bd9", "#e08a2e", "#b5462f"]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for a, mk, title in zip(ax, (fx, bc), ("fixed regime", "business cycle")):
    S = Surface(mk)
    for t, c in zip(ts, cols):
        cc, vv = S.at(t, ps); a.plot(ps, cc/vv, color=c, lw=1.6, label=f"$t={t}$")
    a.axhline(1, color="0.4", ls="--", lw=1); a.axvline(mk["p0"], color="0.7", ls=":", lw=1)
    a.set_title(title); a.set_xlabel("belief $p$"); a.set_xlim(0, 1)
ax[0].set_ylabel("$s(t,p)$"); ax[0].legend(frameon=False, fontsize=9, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_s_tp.pdf")); fig.savefig(os.path.join(HERE, "fig_s_tp.png"), dpi=130)
for mk in (fx, bc):
    S = Surface(mk)
    for t in ts:
        cc, vv = S.at(t, ps); r = cc/vv
        print(mk["name"], f"t={t}", "min", r.min().round(3), "at p", ps[np.argmin(r)].round(3), "max", r.max().round(3))
