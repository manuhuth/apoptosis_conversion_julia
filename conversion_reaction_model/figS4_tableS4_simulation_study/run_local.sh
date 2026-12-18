#!/bin/bash
# Runs the tasks of the simulation study locally (from this folder): one Julia process with one thread per task
# (dataset, data combination, noise factor), NPAR tasks in parallel: datasets 1..100, noise factors 1 2 4, the seven
# data combinations, 20 starts per fit, 1000 iterations = 2100 tasks.
#   ./run_local.sh [NPAR]
# Per-task output goes to tasks/noise_<f>/d<ddd>/<scenario>/ and logs to tasks/logs/; a task whose errors.csv exists
# is skipped. Afterwards aggregate with
#   julia --project=../../MixedEffectDataIntegration collect.jl
set -uo pipefail
cd "$(dirname "$0")"
NPAR=${1:-1}
export OUT=tasks
mkdir -p $OUT/logs
run_task() {
    d=$1 sc=$2 f=$3
    dir=$OUT/noise_$f/d$(printf %03d "$d")/$sc
    [ -f "$dir/errors.csv" ] && { echo "skip noise $f d$d $sc"; return 0; }
    echo "start noise $f d$d $sc"
    DATASET=$d SCENARIO=$sc NOISE_FACTOR=$f OUTPUT=$OUT \
        JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        julia -t 1 --startup-file=no --project=../../MixedEffectDataIntegration study.jl \
        > "$OUT/logs/study_noise_${f}_d$(printf %03d "$d")_$sc.log" 2>&1
    echo "end noise $f d$d $sc exit $?"   # a failed task does not stop the others, its errors.csv is missing
}
export -f run_task
for f in 1 2 4; do for d in $(seq 1 100); do for sc in SCTL_PA_SCSH PA_SCSH SCTL_SCSH SCTL_PA SCTL PA SCSH; do echo "$d $sc $f"; done; done; done |
    xargs -P "$NPAR" -L1 bash -c 'run_task $0 $1 $2'
