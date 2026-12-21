# Inefficiency and Redistribution in a Partial-Information Relative-Performance Portfolio Game — replication code

Code for the paper by **Aditya Chouhan** and **Thirumulanathan D** (IIT Kanpur).
It produces every number, table and figure of Section 5 and Appendix C, and the
numerical example in Section 4.5. It also contains numerical checks of several
results that are proved in the paper.

No data are used. The markets are calibrated by hand (Section 5), and every
random experiment is seeded, so every run gives the same output.

## Requirements

- Python 3.10 or later
- numpy ≥ 2.0, scipy, matplotlib

```bash
pip install -r requirements.txt
```

The code was tested with Python 3.13, numpy 2.5.3, scipy 1.18.1 and matplotlib 3.11.2.

## Running everything

```bash
bash run_all.sh
```

This runs every script in order and takes about 10 minutes on a laptop. It
writes each script's output to `logs/<script>.txt`. It also writes the two
figures: `fig_s_tp.pdf` (Figure 1) and `sweep/fig_s_sweep.pdf` (Figure 2).

To run one script by hand, go to that script's folder and run it there, for example:

```bash
cd sweep
python run_sweep.py
```

The scripts import modules from their own folder. If your Python sets
`PYTHONSAFEPATH`, run them as `PYTHONPATH=. python script.py`.

## Which script produces what

### Main folder (Sections 4.5–5 and Appendix C)

| Script | Time | Produces |
|---|---|---|
| `calib.py` | ~10 s | Table 1: the two markets (s, m_R, v_R, ψ, φ, γ̄, Nash positions). Appendix C: the solver's 1+Λ and the exact fixed-regime quadrature (m_R = 0.24714, v_R = 0.28493, Λ = 0.23942) |
| `example.py` | ~10 s | Table 2 and Section 5.2: the best and the full-information own shares, their values in bp (0.70 / 0.46 and 0.67 / −0.46, with 96%), the reach bounds against the distances to the target, the rescaling bound and the whole inefficiency in bp (4.18 / 2.43, recovered 17% / 19%; 43.1 / 45.7), and the ten-year business cycle (s = 0.883, −0.05 bp). Start of Section 5: φ(0,p₀) across horizons |
| `fig_s_tp.py` | ~10 s | Figure 1, s(t,p) (minimum at t = 0: 0.822 fixed regime, 0.896 business cycle) |
| `commit_table.py` | ~10 s | Table 3: the re-optimised own share and the cost ℓ of keeping the time-0 contract. End of Section 5.3: the gains in bp |
| `mc_check.py` | ~20 s | Table 4 (Appendix C): Monte Carlo checks of the solver |
| `checks.py` | ~15 s | Brute-force checks of Proposition 4.12 (the two parts of the gap, the sign of the best own shares, the reversal condition (4.31), part (iii)), Section 4.7 (learning as risk aversion), Lemma 4.3(d), and Proposition 4.15(i) |

Modules imported by these scripts:
- `s_solver.py`: the log-odds PDE solver (Appendix C).
- `calib.py`: the markets, moments, Λ, the quadrature, the Monte Carlo scheme and the surface s(t,p).
- `contracts.py`: the closed forms of Theorems B and D.

### `sweep/` (Section 4.5, Section 5.1 and Figure 2)

| Script | Time | Produces |
|---|---|---|
| `validate.py` | ~15 s | Appendix C: the solver against the exact fixed-regime formula (error ≤ 6×10⁻⁴) |
| `check_limits.py` | ~5 s | Proposition 4.9(iii) near maturity and 4.9(iv) long-horizon limit |
| `make_figure.py` | ~5 s | Figure 2 (`fig_s_sweep.pdf`), and the check in its caption (in the third panel the curve for p₀ = 0.5 is within 0.01 of the other two) |
| `fixed_exact.py` | ~2.5 min | Section 4.5: the pointwise counterexample (ratio 1.004, s = 0.988), and a grid test of s ≤ 1 (Corollary 4.10) |
| `run_sweep.py` | ~4 min | Section 5.1: the largest and smallest s (0.998, 0.9996, 0.022, 0.121) and the share of cases where s is not monotone in the horizon (6%, 47%) |

`sweep/s_solver.py` is an identical copy of the main folder's solver, so that this folder runs on its own.

### `proof_checks/` (numerical checks of proved results; no number in the paper comes from here)

| Script | Checks |
|---|---|
| `cap_norm.py` | Lemma 4.3(d): sup ‖(I+M)⁻¹‖ = 1/(1−θ_c) |
| `transport_1d.py` | Theorem C(i) in one dimension: T′ ≥ 1 and the lower bound E[h − 1/h − 2 log h] |
| `strict_bound.py` | Lemma B.5: the uniform lower bound on random mixtures |
| `flow_bound.py` | Lemma B.3(a): the gradient bound for the value of a bounded flow |
| `gauss_mix_kl.py` | Theorem C(i) on random Gaussian location mixtures |

## Citation

If you use this code, please cite the paper:

> A. Chouhan and Thirumulanathan D, *Inefficiency and Redistribution in a
> Partial-Information Relative-Performance Portfolio Game*, 2026.

## Licence

MIT (see `LICENSE`).
