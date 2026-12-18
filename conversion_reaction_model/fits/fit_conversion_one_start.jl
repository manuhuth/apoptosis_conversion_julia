# One NoLimits fit of the conversion reaction model from one start point, using first-order conditional estimation
# with interaction (FOCEI) and the InteriorPointBFGS outer optimizer.
# Reads  : start vector number `START` (row of data/ConversionReaction/start_points_200.csv of the package) and the
#          dataset data/ConversionReaction/simulated_seed20261019 of the package (sctl.csv, sctl_events.csv, pa.csv,
#          scsh.csv).
# Writes : trace_<START>.csv (one line per iteration: iteration, time, objective, log_xi), parameter_estimate_<START>.txt (log_xi,
#          7 lines), random_effect_modes_<START>.csv (random-effect modes) and the other result files of save_result, to OUTPUT (default
#          ./out next to this script).
# Run    : from this folder, one process per start and scenario (see run_task.sh and run_local.sh):
#   START=7 DATA=SCTL_PA_SCSH julia -t 1 --project=../../MixedEffectDataIntegration fit_conversion_one_start.jl
# Environment variables: START (1..200), WEIGHTED (true: SCTL cells weighted by 1/N), NODES (Gauss-Hermite nodes per
# dimension for PA and SCSH, 12), OUTPUT, DATA.
# DATA names the datasets of the scenario: SCTL_PA_SCSH (default), PA_SCSH, SCTL_SCSH, SCTL_PA, SCTL, PA, SCSH. Without
# SCTL there are no random-effect modes and InteriorPointBFGS minimizes the PA and SCSH objective directly.
using MixedEffectDataIntegration.ConversionReaction: conversion_model, data_model, pa_scsh_objective, theta_lb,
                                                    theta_ub, clamp_inside, read_starts, cell_b,
                                                    save_result, load_pa, load_scsh, load_sctl, data_dir
using NoLimits: set_solver_config, get_params, fit_model, FOCEI, NewtonInner, FisherInformationCurvature,
                AcceptedWarmStarts
using InteriorPointBFGS: IPBFGS, ipbfgs
using ForwardDiff: gradient
using OrdinaryDiffEq: Tsit5
using ComponentArrays: ComponentArray, getaxes
using Random: Xoshiro

# ---- Settings
const START      = parse(Int, get(ENV, "START", "1"))               # row of start_points_200.csv
const WEIGHTED   = parse(Bool, get(ENV, "WEIGHTED", "true"))        # SCTL cells with weight 1/N
const ITERATIONS = 1000                                              # maximal iterations of the outer optimizer
const OUTPUT     = get(ENV, "OUTPUT", joinpath(@__DIR__, "out"))    # result and trace files
const NODES      = parse(Int, get(ENV, "NODES", "12"))              # Gauss-Hermite nodes per dimension
const DATA       = split(get(ENV, "DATA", "SCTL_PA_SCSH"), "_")     # datasets of the fit
issubset(DATA, ("SCTL", "PA", "SCSH")) || error("DATA: use SCTL, PA and SCSH joined by _, got $DATA")
const DATA_DIR   = joinpath(data_dir, "simulated_seed20261019")     # sctl.csv, sctl_events.csv, pa.csv, scsh.csv
const NAME       = string(START)

# ---- Model and data: Tsit5 with tolerances 1e-12 (a larger absolute tolerance gives event-time gradients with
#      errors of 1e-4 in log_s for cells with a late event)
model = set_solver_config(conversion_model(); alg = Tsit5(), saveat_mode = :saveat,
                          kwargs = (; abstol = 1e-12, reltol = 1e-12))
datamodel = data_model(model; weighted = WEIGHTED, sctl = load_sctl(DATA_DIR))
extra_objective = "PA" in DATA || "SCSH" in DATA ?
    pa_scsh_objective("PA" in DATA ? load_pa(joinpath(DATA_DIR, "pa.csv")) : nothing,
                      "SCSH" in DATA ? load_scsh(joinpath(DATA_DIR, "scsh.csv")) : nothing; nodes = NODES) : nothing

# ---- Parameters log_xi within the bounds theta_lb, theta_ub, start clamped 1e-8 inside. NoLimits takes the start
#      on the natural scale, exp(theta_0).
parameter_axes = getaxes(get_params(datamodel; scale = :untransformed))
lower, upper = ComponentArray(theta_lb, parameter_axes), ComponentArray(theta_ub, parameter_axes)
theta_0 = ComponentArray(clamp_inside(read_starts()[START, :]), parameter_axes)

# ---- FOCEI: InteriorPointBFGS outer, trust-region Gauss-Newton inner solve, warm starts committed at accepted
#      iterates, inner multistart at the start and at every 10th accepted iterate (seeded per cell)
focei(iterations, callback) =
    FOCEI(; optimizer = IPBFGS(), optim_kwargs = (; maxiters = iterations, callback), lb = lower, ub = upper,
          precondition = false, inner_grad_tol = 1e-4, multistart_n = 0, multistart_k = 0,
          inner_optimizer = NewtonInner(; curvature = FisherInformationCurvature(true), x_abstol = 1e-10,
                                        maxiters = 1000, globalization = :trust_region),
          warm_starts = AcceptedWarmStarts(; multistart_every = 10, initial_multistart = true, refresh = false,
                                           seed = 0))
start_time = time()
trace = NamedTuple[]
mkpath(OUTPUT)
trace_file = open(joinpath(OUTPUT, "trace_$NAME.csv"), "w")    # one line per iteration
function log_iteration(state, objective)
    elapsed = time() - start_time
    row = (iteration = state.iter, time = elapsed, F = objective, xi = collect(state.u))
    push!(trace, row)
    println(trace_file, join([row.iteration; row.time; row.F; row.xi], ",")); flush(trace_file)   # as save_result
    println("iteration ", state.iter, "  objective ", objective, "  ", round(elapsed; digits = 1), " s"); flush(stdout)
    false
end

# ---- Fit
if "SCTL" ∉ DATA                              # PA and/or SCSH: InteriorPointBFGS with the settings of the FOCEI outer loop
    objective(theta) = extra_objective(exp.(theta))
    result = ipbfgs(theta -> (objective(theta), gradient(objective, theta)), collect(theta_0), theta_lb, theta_ub,
                    IPBFGS(; maxiters = ITERATIONS); callback = s -> log_iteration((; iter = s.iter, u = s.x), s.f))
    theta_hat, F_hat = result.x, result.f
else
    result = fit_model(datamodel, focei(ITERATIONS, log_iteration); extra_objective, theta_0_untransformed = exp.(theta_0),
                       rng = Xoshiro(1))
    theta_hat, F_hat, result_modes = result.result.raw.x, result.result.raw.f, result
end

# ---- Results (log_xi)
xi_hat = collect(theta_hat)
println("objective ", F_hat, "  time ", round(time() - start_time; digits = 1), " s\nparameter estimate ", xi_hat)
close(trace_file)
save_result(OUTPUT, NAME; xi_hat, trace, b = "SCTL" in DATA ? cell_b(datamodel, result_modes, xi_hat) : [])
