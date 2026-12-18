#!/bin/bash
# Runs study.jl for the five population vectors of data/thetas.txt, one after the other, THREADS threads each
# (one cell per thread).
# Usage (from this folder):  THREADS=8 bash run_local.sh      then:  python3 analyse.py
set -euo pipefail
cd "$(dirname "$0")"
for theta in $(cat data/thetas.txt); do
    THETA=$theta julia -t "${THREADS:-8}" --project=../../MixedEffectDataIntegration study.jl
done
