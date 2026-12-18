#!/bin/bash
# Recomputes the results of Figure 3 into results/ (production settings of the paper), then plot with:
# python3 plot_figure3.py
# Run from this folder: bash run_all.sh    (THREADS=8 by default)
set -e
cd "$(dirname "$0")"
T=${THREADS:-8}
PKG=../../MixedEffectDataIntegration
XI_APO=../fits/results/all/parameter_estimate.txt            # apoptosis estimate, all data weighted (start 334)
XI_CONV=../../conversion_reaction_model/weighting_unweighted_vs_weighted/results/weighted/parameter_estimate.txt    # conversion estimate, weighted optimum
J="julia -t $T --project=$PKG"

julia accuracy_conversion.jl results/conversion $XI_CONV                      # sigma points, GH 2..14, Monte Carlo 100/1000/10000/50000 x 100 sets (seed 20261019)
$J apoptosis.jl results/apoptosis_exp10 $XI_APO weighted_start334 10          # experiment 10: scatter data (a, b), GH reference
$J gh_scatter_apoptosis.jl results/apoptosis_exp10/scatter_gauss_hermite_weighted_start334_10.csv $XI_APO   # 216 GH nodes (a)
$J accuracy_apoptosis.jl results/apoptosis gh $XI_APO                         # GH reference (24 nodes), GH and sigma-point errors
# Monte Carlo, N draws, sets, seed (set labels seed*1000 + k); 50000 draws: two runs of 50 sets
$J accuracy_apoptosis.jl results/apoptosis mc $XI_APO 100 100 1
$J accuracy_apoptosis.jl results/apoptosis mc $XI_APO 1000 100 3
$J accuracy_apoptosis.jl results/apoptosis mc $XI_APO 10000 100 5
$J accuracy_apoptosis.jl results/apoptosis mc $XI_APO 50000 50 9
$J accuracy_apoptosis.jl results/apoptosis mc $XI_APO 50000 50 10
