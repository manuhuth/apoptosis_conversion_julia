#!/bin/bash
# Runs the multistart fits of one data combination for a range of the 600 start points, NPAR starts at a time.
#   ./run_local.sh ROW [FIRST [LAST]]      ROW = all | cd95 | sctl_pa | sctl_scsh | pa_scsh, starts FIRST..LAST (default 1..600)
# Environment: NPAR (parallel starts, default 1), THREADS (Julia threads per start, default 8), ITERATIONS (default 1000),
# OUT (default ./out). Reads ../../MixedEffectDataIntegration (the package and the start points), writes
# $OUT/$ROW/{trace,parameter_estimate,random_effect_modes}_<k>.csv/txt per start and $OUT/$ROW/stdout_<k>.txt. Starts with an
# existing parameter estimate file are skipped. Afterwards
#   python3 collect_starts.py out        writes the per-start tables out/<ROW>_starts.csv (compare with results/<ROW>/starts.csv)
set -euo pipefail
ROW=${1:?ROW}; FIRST=${2:-1}; LAST=${3:-600}
HERE=$(cd "$(dirname "$0")" && pwd)
export OUT=${OUT:-$HERE/out} ITERATIONS=${ITERATIONS:-1000} THREADS=${THREADS:-8} ROW HERE
unset DATA FIXED FIXED_FILE
case $ROW in    # experiments of the objective (DATA) and entries of xi fixed at the all-data estimate (FIXED)
  all)       SCRIPT=fit_one_start.jl ;;
  sctl_scsh) SCRIPT=fit_one_start.jl; export DATA=1,2,3,4,5,6,7,8,13,14 ;;
  sctl_pa)   SCRIPT=fit_one_start.jl; export DATA=1,2,3,4,5,6,7,8,9,10,11,12 ;;
  cd95)      SCRIPT=fit_one_start.jl; export DATA=1,2,3,4,9,10,11,13,14 FIXED=13,18,20,31,33 ;;
  pa_scsh)   SCRIPT=fit_pa_scsh.jl;   export DATA=9,10,11,12,13,14 FIXED=11,22,23,24,35 ;;
  *) echo "unknown ROW $ROW"; exit 1 ;;
esac
[ -n "${FIXED:-}" ] && export FIXED_FILE=$HERE/results/all/parameter_estimate.txt
export SCRIPT
mkdir -p "$OUT/$ROW"
one() {
  k=$1
  [ -f "$OUT/$ROW/parameter_estimate_$k.txt" ] && { echo "start $k done"; return; }
  START=$k OUTPUT=$OUT/$ROW julia --startup-file=no --project="$HERE/../../MixedEffectDataIntegration" \
      --threads="$THREADS" "$HERE/$SCRIPT" > "$OUT/$ROW/stdout_$k.txt" 2>&1 && echo "start $k finished" || echo "start $k FAILED"
}
export -f one
seq "$FIRST" "$LAST" | xargs -P "${NPAR:-1}" -I{} bash -c 'one {}'
