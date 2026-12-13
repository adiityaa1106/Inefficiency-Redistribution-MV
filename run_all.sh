#!/usr/bin/env bash
# Runs every script and writes its output to logs/<script>.txt (~10 min in total).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"; mkdir -p "$ROOT/logs"
run() { (cd "$ROOT/$1" && echo ">> $1/$2" && PYTHONPATH=. python "$2" | tee "$ROOT/logs/${2%.py}.txt"); }
for s in calib.py example.py fig_s_tp.py commit_table.py mc_check.py checks.py; do run . "$s"; done
for s in validate.py check_limits.py make_figure.py fixed_exact.py run_sweep.py; do run sweep "$s"; done
for s in cap_norm.py transport_1d.py strict_bound.py flow_bound.py gauss_mix_kl.py; do run proof_checks "$s"; done
echo "Done. Outputs are in logs/; figures are fig_s_tp.pdf and sweep/fig_s_sweep.pdf."
