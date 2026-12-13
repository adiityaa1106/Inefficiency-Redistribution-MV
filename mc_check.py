"""Table 4 (Appendix C): Monte Carlo checks of the solver's m_R, v_R and 1+Lambda in the two markets (~20 s)."""
from calib import markets, moments, Lam, mc_check
bc, fx = markets()
print(f"{'market':15s} {'m_R solver':>10s} {'m_R MC (se)':>18s} {'v_R solver':>10s} {'v_R MC (se)':>18s} {'1+L solver':>10s} {'1+L MC (se)':>18s}")
for mk, n, dt, seed in ((fx, 100000, 1e-3, 7), (bc, 20000, 5e-4, 1)):
    mo = moments(mk); L = Lam(mk); mc = mc_check(mk, n, dt, seed=seed)
    cell = lambda k: f"{mc[k][0]:.4f} ({mc[k][1]:.4f})"
    print(f"{mk['name']:15s} {mo['mR']:10.4f} {cell('mR'):>18s} {mo['vR']:10.4f} {cell('vR'):>18s} {1+L:10.4f} {cell('EZ2'):>18s}")
