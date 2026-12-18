# One fit of the population-average (PA) and single-cell snapshot (SCSH) objective -(log-likelihood of PA + log-likelihood
# of SCSH) of the extrinsic apoptosis model from one start point, without single-cell time-lapse data (no inner problem);
# row pa_scsh of Figure 5. The optimizer is the one of fit_one_start.jl: InteriorPointBFGS with its default settings and maxiters =
# ITERATIONS, optimizer coordinates (entry 22 = log alpha) and bounds, start clamped 1e-8 inside, called as NoLimits calls
# it with precondition = false (InteriorPointBFGS.ipbfgs on the free entries). Gradient by ForwardDiff. PA means by
# Gauss-Hermite quadrature with 6 nodes per dimension.
#
# Reads    ../../MixedEffectDataIntegration/data/ExtrinsicApoptosis (data and start_points_600/start_<START>.txt)
#          FIXED_FILE (35 values log_xi) if FIXED is set
# Writes   OUTPUT/trace_<START>.csv (one line per iteration: iteration, time, objective, xi), at the end
#          OUTPUT/parameter_estimate_<START>.txt and OUTPUT/random_effect_modes_<START>.csv (empty, no cells)
# Run      (from this folder; run_local.sh calls this script for a range of starts)
#   START=342 FIXED=11,22,23,24,35 FIXED_FILE=results/all/parameter_estimate.txt julia -t 8 --project=../../MixedEffectDataIntegration fit_pa_scsh.jl
# Environment variables: START (required, 1 to 600), ITERATIONS (default 1000), OUTPUT (default ./out), DATA (default
# 9,10,11,12,13,14), FIXED and FIXED_FILE as in fit_one_start.jl. Row pa_scsh uses FIXED=11,22,23,24,35, the entries that do
# not enter the PA and SCSH objective, fixed at the all-data estimate.
using MixedEffectDataIntegration.ExtrinsicApoptosis: theta_lb, theta_ub, to_optimizer_parameters, from_optimizer_parameters,
                                                    clamp_inside, read_start, data_dir, load_pa, load_scsh,
                                                    PA_loglikelihood, SCSH_loglikelihood
using InteriorPointBFGS: IPBFGS, ipbfgs
using ForwardDiff
using CSV, DataFrames

haskey(ENV, "START") || error("set START (1 to 600)")
const START      = parse(Int, ENV["START"])
const ITERATIONS = parse(Int, get(ENV, "ITERATIONS", "1000"))
const OUTPUT     = get(ENV, "OUTPUT", joinpath(@__DIR__, "out"))
const DATA       = parse.(Int, split(get(ENV, "DATA", "9,10,11,12,13,14"), ","))
const FIXED      = haskey(ENV, "FIXED") ? parse.(Int, split(ENV["FIXED"], ",")) : Int[]
const XI_FIXED   = isempty(FIXED) ? nothing : read_start(ENV["FIXED_FILE"])
const FREE       = setdiff(1:35, FIXED)

pa_all = load_pa()
pa = (tc = pa_all.tc[[e in DATA for e in (9, 10)]], t0 = pa_all.t0[[e in DATA for e in (11, 12)]])
scsh = load_scsh()[[e in DATA for e in CSV.read(joinpath(data_dir, "scsh.csv"), DataFrame).experiment]]
(!(isempty(pa.tc) && isempty(pa.t0)) && !isempty(scsh)) || error("DATA $DATA: needs PA and SCSH")    # core sums fail on empty sets

# objective in the free optimizer coordinates, the fixed ones at FIXED_FILE
full_theta(u) = isempty(FIXED) ? collect(u) : (theta = to_optimizer_parameters(XI_FIXED);
                                               theta = convert(Vector{eltype(u)}, theta); theta[FREE] = u; theta)
objective(u) = (xi = from_optimizer_parameters(full_theta(u));
                -(PA_loglikelihood(xi, pa; means = :gauss_hermite, nodes = 6) + SCSH_loglikelihood(xi, scsh)))
fg(u) = (f = objective(u); (f, ForwardDiff.gradient(objective, u)))   # a failed PA solve gives f = Inf, the optimizer rejects it

start_file = joinpath(data_dir, "start_points_600", "start_$START.txt")
theta_0 = clamp_inside(to_optimizer_parameters(read_start(start_file)))
isempty(FIXED) || (theta_0[FIXED] .= to_optimizer_parameters(XI_FIXED)[FIXED])
println("PA and SCSH  DATA $DATA  PA tc ", length(pa.tc), " t0 ", length(pa.t0), "  SCSH rows ", length(scsh),
        "  FIXED $FIXED  start $(basename(start_file))"); flush(stdout)

start_time = time()
mkpath(OUTPUT)
trace_file = open(joinpath(OUTPUT, "trace_$START.csv"), "w")    # one line per iteration
function log_iteration(state)
    elapsed = time() - start_time
    println(trace_file, join([state.iter; elapsed; state.f; from_optimizer_parameters(full_theta(state.x))], ","))
    flush(trace_file)
    println("iteration ", state.iter, "  objective ", state.f, "  ", round(elapsed; digits = 1), " s"); flush(stdout)
    false
end

result = ipbfgs(fg, theta_0[FREE], theta_lb[FREE], theta_ub[FREE], IPBFGS(; maxiters = ITERATIONS);
                callback = log_iteration)
xi_hat, objective_hat = from_optimizer_parameters(full_theta(result.x)), result.f
println("objective ", objective_hat, "  status ", result.status, "  time ", round(time() - start_time; digits = 1),
        " s\nparameter estimate ", xi_hat)
close(trace_file)
write(joinpath(OUTPUT, "parameter_estimate_$START.txt"), join(xi_hat, "\n") * "\n")
write(joinpath(OUTPUT, "random_effect_modes_$START.csv"), "\n")
