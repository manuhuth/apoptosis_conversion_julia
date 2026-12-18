#!/bin/bash
# The 50 starts of both arms (weighted and unweighted), NPAR fits in parallel (1 thread each).
#   bash run_local.sh [NPAR]        default NPAR=4
# Finished tasks are skipped. Afterwards: python3 collect.py, then compare.jl.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
npar=${1:-4}
for a in weighted unweighted; do for k in $(seq 1 50); do echo "$a $k"; done; done | xargs -P "$npar" -L1 bash "$here/run_task.sh"
