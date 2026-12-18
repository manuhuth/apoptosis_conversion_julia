#!/bin/bash
# Local per-task runs of the Figure 7 computations (all tasks of one row in parallel with xargs).
#   ./run_local.sh <stage> <row> [ranks]        e.g.  NPAR=2 THREADS=8 ./run_local.sh hessian cd95 1,2,3
# stage hessian: row in all, cd95, sctl_pa, pa_scsh, sctl_scsh. Writes results/hessian_<row>_rank<r>_start<k>/
#   (full set of files; the shipped results keep only eigenvalues.csv, objective_check.csv and the first-order conditional
#   estimation with interaction (FOCEI) block hessian_focei.csv)
#   all        hessian_all.jl (h = 1e-2), needs the modes of the start: shipped for rank 1 only (../fits/results/all), the
#              shipped results of ranks 2-10 are not reproducible with this script
#   cd95, sctl_pa, pa_scsh   hessian.jl (h = 1e-2), cd95/pa_scsh: 30 free parameters
#   sctl_scsh  hessian_mc.jl at the refit of results/refit_sctl_scsh_rank<r>_start<k> (H_STEP=3e-4, FIX_MODE_CELLS=160)
# stage refit (row sctl_scsh only): refit.jl in two steps per task, 1) refit of the multistart endpoint into
#   work_refit_stage1_rank<r>_start<k>/ (MU0=1e-6), 2) a copy of it continued with CONTINUE=1 FIX_MODE_CELLS=160
#   GTOL_RESTART=Inf MU0=1e-6 into results/refit_sctl_scsh_rank<r>_start<k>/. The folder work_refit_stage1_* is a work folder
#   and can be deleted afterwards.
# ranks: comma separated list from data/hessian_starts.csv (default 1-10). Environment: NPAR (parallel tasks, default 1),
# THREADS (Julia threads per task, default 8).
set -euo pipefail
cd "$(dirname "$0")"
PROJ=../../MixedEffectDataIntegration
STAGE=${1:?stage}; ROW=${2:?row}; RANKS=${3:-1,2,3,4,5,6,7,8,9,10}
NPAR=${NPAR:-1}; THREADS=${THREADS:-8}
export OMP_NUM_THREADS=1
JL="julia --startup-file=no --project=$PROJ --threads=$THREADS"
task() {   # $1 stage, $2 row, $3 rank
  local stage=$1 row=$2 rank=$3 k name
  k=$(awk -F, -v c="$row" -v r="$rank" '$1 == c && $2 == r {print $3}' data/hessian_starts.csv)
  [ -n "$k" ] || { echo "no start for $row rank $rank"; return 1; }
  name=rank${rank}_start$k
  case "$stage/$row" in
    hessian/all)
      objective=$(awk -F, -v c=all -v r="$rank" '$1 == c && $2 == r {print $4}' data/hessian_starts.csv)
      estimate=data/multistart_fit_all/parameter_estimate_$k.txt; modes=data/multistart_fit_all/random_effect_modes_$k.csv
      [ -f "$estimate" ] || estimate=../fits/results/all/parameter_estimate.txt      # the best start (rank 1) is stored once, in ../fits/results/all
      [ -f "$modes" ] || modes=../fits/results/all/random_effect_modes.csv
      mkdir -p results/hessian_all_$name
      $JL hessian_all.jl "$estimate" "$modes" results/hessian_all_$name "$objective" ;;
    hessian/cd95|hessian/sctl_pa|hessian/pa_scsh)
      mkdir -p results/hessian_${row}_$name
      $JL hessian.jl "$row" "$k" results/hessian_${row}_$name ;;
    hessian/sctl_scsh)
      mkdir -p results/hessian_sctl_scsh_$name
      H_STEP=3e-4 FIX_MODE_CELLS=160 $JL hessian_mc.jl sctl_scsh "$k" results/refit_sctl_scsh_$name results/hessian_sctl_scsh_$name ;;
    refit/sctl_scsh)
      mkdir -p work_refit_stage1_$name
      MU0=1e-6 $JL refit.jl sctl_scsh "$k" work_refit_stage1_$name
      rm -rf results/refit_sctl_scsh_$name; cp -rp work_refit_stage1_$name results/refit_sctl_scsh_$name
      CONTINUE=1 FIX_MODE_CELLS=160 GTOL_RESTART=Inf MU0=1e-6 $JL refit.jl sctl_scsh "$k" results/refit_sctl_scsh_$name ;;
    *) echo "unknown stage/row $stage/$row"; return 1 ;;
  esac
}
export -f task; export JL
echo "$RANKS" | tr ',' '\n' | xargs -P "$NPAR" -I{} bash -c 'task "$0" "$1" {}' "$STAGE" "$ROW"
