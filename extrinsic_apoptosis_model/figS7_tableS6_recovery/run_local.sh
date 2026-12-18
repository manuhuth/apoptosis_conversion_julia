#!/bin/bash
# Local run of the whole recovery study: for each dataset in D1..D2, 10 fits of the weighted model (start 1 = truth start,
# starts 2..10 = Latin hypercube starts), then the sandwich step at the best of starts 2..10. Defaults: D1=1 D2=100.
# Each fit is one Julia process with THREADS threads, NPAR fits run in parallel. Finished fits and intervals are skipped.
# Usage (from this folder):  NPAR=4 THREADS=8 bash run_local.sh
# Then:  python3 collect_results.py && python3 coverage.py && python3 plot_recovery.py
set -uo pipefail
cd "$(dirname "$0")"
D1=${D1:-1}; D2=${D2:-100}; STARTS=${STARTS:-10}; ITERATIONS=${ITERATIONS:-1000}; NPAR=${NPAR:-1}; THREADS=${THREADS:-8}
OUT=${OUT:-$PWD/results/raw}
export OUT STARTS ITERATIONS THREADS
PROJECT=../../MixedEffectDataIntegration
export PROJECT

fit_one() {    # <dataset> <start>
  local d=$1 k=$2 dir
  dir=$OUT/d$(printf %03d $d)/start$k
  [ -f $dir/errors.csv ] && return 0
  mkdir -p $dir
  DATASET=$d START=$k OUTPUT=$OUT julia --threads=$THREADS --project=$PROJECT study.jl > /dev/null
}
export -f fit_one

for d in $(seq $D1 $D2); do for k in $(seq 1 $STARTS); do echo $d $k; done; done | xargs -P $NPAR -L1 bash -c 'fit_one "$@"' _

for d in $(seq $D1 $D2); do
  dir=$OUT/d$(printf %03d $d)/sandwich
  [ -f $dir/intervals.csv ] && continue
  mkdir -p $dir
  DATASET=$d SANDWICH=$STARTS SANDWICH_FIRST=2 SANDWICH_X_ABSTOL=1e-10 OUTPUT=$OUT \
    julia --threads=$THREADS --project=$PROJECT study.jl > /dev/null
done
