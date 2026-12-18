#!/bin/bash
# Computes the prediction exports of Figure 5 and Figure S5 (results/<scenario>/*.csv), one scenario after the other.
#   ./run_local.sh [SCENARIO ...]      default: all pa_scsh sctl_scsh sctl_pa cd95
# Environment: THREADS (Julia threads, default 8). Needs the fits in ../fits/results.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
for s in "${@:-all pa_scsh sctl_scsh sctl_pa cd95}"; do
  for x in $s; do
    julia --startup-file=no --project="$HERE/../../MixedEffectDataIntegration" --threads="${THREADS:-8}" "$HERE/export_predictions.jl" "$x"
  done
done
