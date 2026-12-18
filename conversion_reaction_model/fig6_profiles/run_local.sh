#!/bin/bash
# Local runner for the per-task Julia scripts of this folder (run from this folder).
#   ./run_local.sh profile [NPAR]      profile.jl for TASK=0..39, NPAR parallel runs
#   ./run_local.sh reevaluate [NPAR]   reevaluate_tau.jl for the four SCTL scenarios
# Each run uses one Julia thread. profile.jl reads and extends results/profiles (see profile.jl); run it
# in this order: profile (until all points pass the quality gate), reevaluate, then analyse_profile_checks.py,
# identifiability.py and plot_profiles.py.
set -euo pipefail
cd "$(dirname "$0")"
PROJECT=../../MixedEffectDataIntegration
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
NPAR=${2:-1}
case "${1:-}" in
  profile)
    seq 0 39 | xargs -P "$NPAR" -I{} env TASK={} julia -t 1 --startup-file=no --project=$PROJECT profile.jl ;;
  reevaluate)
    printf '%s\n' SCTL_PA_SCSH SCTL_SCSH SCTL_PA SCTL | xargs -P "$NPAR" -I{} env SCENARIO={} julia -t 1 --startup-file=no --project=$PROJECT reevaluate_tau.jl ;;
  *) echo "usage: $0 profile [NPAR] | $0 reevaluate [NPAR]"; exit 1 ;;
esac
