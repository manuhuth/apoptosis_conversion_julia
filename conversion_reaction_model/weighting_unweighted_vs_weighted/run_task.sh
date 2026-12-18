#!/bin/bash
# One conversion fit of ../fits/fit_conversion_one_start.jl for task k (1..50) of data/start_rows.txt
# (k, row of data/ConversionReaction/start_points_200.csv of the package): all three data types
# (SCTL_PA_SCSH), PA and SCSH means Gauss-Hermite 12 nodes, 1000 iterations, 1 thread.
#   bash run_task.sh <weighted|unweighted> <k>
# weighted: SCTL cells weight 1/N, unweighted: weight 1. The 50 tasks are the same for both arms.
# Writes out/<arm>/start_<k>/{trace,parameter_estimate,random_effect_modes}_<row>.*, summary.txt, log.txt; skips a task with summary.txt.
# OUT_ROOT overrides the folder ./out.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
arm=$1 k=$2
case $arm in weighted) weighted=true ;; unweighted) weighted=false ;; *) echo "arm: weighted or unweighted"; exit 1 ;; esac
row=$(awk -v k="$k" '$1 == k {print $2}' "$here/data/start_rows.txt")
out=${OUT_ROOT:-$here/out}/$arm/start_$k
[ -f "$out/summary.txt" ] && { echo "skip $arm $k"; exit 0; }
mkdir -p "$out"
START=$row WEIGHTED=$weighted NODES=12 DATA=SCTL_PA_SCSH OUTPUT=$out JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    julia --startup-file=no --project="$here/../../MixedEffectDataIntegration" --threads=1 -e '
    include(ARGS[1])
    raw = result.result.raw
    status = hasproperty(raw, :status) ? raw.status : :unknown
    line = join([ARGS[2], START, F_hat, status, trace[end].iteration, round(time() - start_time; digits = 1)], "\t")
    println("SUMMARY ", line)
    write(joinpath(OUTPUT, "summary.txt"), "start\tstart_point_row\tobjective\tstatus\titerations\ttime_seconds\n" * line * "\n")' \
    "$here/../fits/fit_conversion_one_start.jl" "$k" > "$out/log.txt" 2>&1
echo "$arm $k (row $row) exit $?"
exit 0    # a failed fit must not stop xargs; the missing summary.txt shows it
