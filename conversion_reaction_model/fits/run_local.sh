#!/bin/bash
# Fits of Figure 4: all 7 scenarios x 200 starts (1400 fits), NPAR fits in parallel (1 thread each).
#   bash run_local.sh [NPAR]
# Default NPAR=4. Finished fits are skipped. Afterwards: python3 collect.py
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
npar=${1:-4}
for s in SCTL_PA_SCSH PA_SCSH SCTL_SCSH SCTL_PA SCTL PA SCSH; do for k in $(seq 1 200); do echo "$s $k"; done; done |
    xargs -P "$npar" -L1 bash "$here/run_task.sh"
