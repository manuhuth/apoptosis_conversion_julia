#!/bin/bash
# Recomputes the saved results of Figure S1 (gradient check) into results/ on one machine. Run from this folder:
#   bash run_local.sh <target>     with <target> one of
#     modes        eta_apoptosis_gn.csv, eta_apoptosis.csv in data/ (modes of the 160 single-cell time-lapse (SCTL) cells at the
#                  check point), run first
#     conversion   results/conversion/ (finite differences, ForwardDiff, reference, timings)
#     pa_scsh      results/apoptosis/pa_scsh_*, fd_pa_scsh_* (3 runs: Gauss-Hermite 9 10, Gauss-Hermite 11-14, sigma points 9-12)
#     sctl         results/apoptosis/ (8 experiments, ForwardDiff and sensitivities; tight 1 = reference settings)
#     fd_sctl      results/apoptosis/ (forward and central finite differences of the SCTL objective: steps 1e-10 ... 1e-1
#                  for tight 0, experiments 1-8; steps 1e-3 and 5e-4 for tight 1, experiments 1 and 5, Richardson check)
#     fd_timing    results/apoptosis/ (finite-difference timings of the 8 SCTL experiments)
#     all          modes, conversion, pa_scsh, sctl, fd_sctl, fd_timing in this order
# Every command below is one task. Each task uses THREADS (default 8) threads; NPAR tasks run in parallel (default 1, keep
# THREADS * NPAR at most the number of cores). Timing columns depend on the machine.
# Plot: python3 plot_figS1_gradient_check.py
set -e
cd "$(dirname "$0")"
T=${THREADS:-8}; NPAR=${NPAR:-1}
J="julia -t $T --project=../../MixedEffectDataIntegration"
A=results/apoptosis
run() { xargs -P "$NPAR" -I{} bash -c '{}'; }   # one command per input line

modes() { $J modes_sens_apoptosis.jl multistart; $J modes_sens_apoptosis.jl polish; }
conversion() { $J conversion_gradients.jl results/conversion; }
pa_scsh() {
  { echo "$J pa_scsh_apoptosis.jl gauss_hermite $A 9 10"
    echo "$J pa_scsh_apoptosis.jl gauss_hermite $A 11 12 13 14"
    echo "$J pa_scsh_apoptosis.jl sigma_points $A 9 10 11 12"; } | run
}
sctl() {
  { for e in 1 2 3 4 5 6 7 8; do echo "$J sctl_methods_apoptosis.jl $e 0 $A"; done
    for e in 1 3 5 6; do echo "$J sctl_methods_apoptosis.jl $e 1 $A"; done
    for e in 2 4 7 8; do echo "$J sctl_methods_apoptosis.jl $e 1 $A sens_only"; done; } | run
}
fd_sctl() {
  { for e in 1 2 3 4 5 6 7 8; do for h in 1e-10 1e-9 1e-8 1e-7 1e-6 1e-5 1e-4 1e-3 1e-2 1e-1; do
      echo "$J fd_sctl_apoptosis.jl $e 0 $A $h"; done; done
    for e in 1 5; do echo "$J fd_sctl_apoptosis.jl $e 1 $A 0.001 0.0005"; done; } | run
}
fd_timing() {
  { for e in 1 2 3 4 5 6 7; do echo "$J fd_timing_apoptosis.jl $e $A"; done
    echo "$J fd_timing_apoptosis.jl 8 $A 1"; } | run     # experiment 8 with 1 repeat
}
case "${1:-}" in
  modes|conversion|pa_scsh|sctl|fd_sctl|fd_timing) "$1" ;;
  all) modes; conversion; pa_scsh; sctl; fd_sctl; fd_timing ;;
  *) sed -n 2,12p "$0"; exit 1 ;;
esac
