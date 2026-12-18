#!/bin/bash
# One fit of the conversion reaction model (fit_conversion_one_start.jl) for one scenario and one start.
#   bash run_task.sh <SCEN> <k>
# SCEN: SCTL_PA_SCSH, PA_SCSH, SCTL_SCSH, SCTL_PA, SCTL, PA or SCSH (datasets of the fit); k: row 1..200 of
# data/ConversionReaction/start_points_200.csv of the package.
# Settings of the fits: weighted, Gauss-Hermite 12 nodes for PA and SCSH, 1000 iterations, 1 thread.
# Writes out/<SCEN>/{trace,parameter_estimate,random_effect_modes}_<k>.*; skips the fit if its parameter_estimate file exists. OUT overrides the folder ./out.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
scen=$1 k=$2
out=${OUT:-$here/out}/$scen
[ -f "$out/parameter_estimate_$k.txt" ] && { echo "skip $scen $k"; exit 0; }
mkdir -p "$out"
START=$k WEIGHTED=true NODES=12 DATA=$scen OUTPUT=$out JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    julia --startup-file=no --project="$here/../../MixedEffectDataIntegration" --threads=1 \
    "$here/fit_conversion_one_start.jl" > "$out/log_$k.txt" 2>&1
echo "$scen $k exit $?"
exit 0    # a failed fit must not stop xargs; the missing parameter_estimate file shows it
