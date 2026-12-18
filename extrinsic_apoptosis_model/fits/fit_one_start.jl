# One fit of the extrinsic apoptosis model by first-order conditional estimation with interaction (FOCEI) from one start
# point (file start_<START>.txt of the 600 start points), optionally on a subset of the data and with some parameters
# fixed. Used for the five data combinations of Figure 5 (rows all, cd95, sctl_pa, sctl_scsh, pa_scsh; pa_scsh has no
# single-cell time-lapse (SCTL) cells and is fitted by fit_pa_scsh.jl).
#
# Reads    ../../MixedEffectDataIntegration/data/ExtrinsicApoptosis (data and start_points_600/start_<START>.txt)
#          FIXED_FILE (35 values log_xi) if FIXED is set
# Writes   OUTPUT/trace_<START>.csv (one line per iteration: iteration, time, objective, xi),
#          OUTPUT/parameter_estimate_<START>.txt, OUTPUT/random_effect_modes_<START>.csv (modes per cell)
# Run      (from this folder; run_local.sh calls this script for a range of starts)
#   START=334 julia -t 8 --project=../../MixedEffectDataIntegration fit_one_start.jl
# Environment variables
#   START       index k of the start, 1 to 600 (required)
#   DATA        experiments of the objective, e.g. 1,2,3,4,9,10,11,13,14 (SCTL cells of 1-8, population-average (PA) data
#               9-12, single-cell snapshot (SCSH) rows of 13, 14). Not set: all 14 experiments
#   FIXED       indices j in 1:35 of xi that are fixed at entry j of FIXED_FILE (NoLimits constants); the others are fitted
#   FIXED_FILE  35 values log_xi (entry 22 = logit(alpha / lin_alpha_max))
#   ITERATIONS  FOCEI iterations (default 1000)
#   OUTPUT      output folder (default ./out)
# The SCTL cells are weighted, the PA means use Gauss-Hermite quadrature with 6 nodes per dimension.
# Rows (set by run_local.sh):
#   all        DATA not set, FIXED not set
#   sctl_scsh  DATA=1,2,3,4,5,6,7,8,13,14
#   sctl_pa    DATA=1,2,3,4,5,6,7,8,9,10,11,12
#   cd95       DATA=1,2,3,4,9,10,11,13,14   FIXED=13,18,20,31,33
using MixedEffectDataIntegration.ExtrinsicApoptosis: apoptosis_model, data_model, pa_scsh_objective, theta_lb, theta_ub,
                                                    to_optimizer_parameters, from_optimizer_parameters, clamp_inside,
                                                    read_start, cell_b, data_dir, load_sctl, load_pa, load_scsh,
                                                    PA_loglikelihood, SCSH_loglikelihood
using MixedEffectDataIntegration: extra_objective as make_extra_objective
using CSV, DataFrames
using NoLimits: set_solver_config, get_params, fit_model, FOCEI, NewtonInner, FisherInformationCurvature,
                AcceptedWarmStarts
using InteriorPointBFGS: IPBFGS
using OrdinaryDiffEq: Tsit5, AutoVern7, Rodas5P
using ComponentArrays: ComponentArray, getaxes
using Random: Xoshiro

# ---- Settings
haskey(ENV, "START") || error("set START (1 to 600)")
const START        = parse(Int, ENV["START"])
const ITERATIONS   = parse(Int, get(ENV, "ITERATIONS", "1000"))
const OUTPUT       = get(ENV, "OUTPUT", joinpath(@__DIR__, "out"))
const DATA         = haskey(ENV, "DATA") ? parse.(Int, split(ENV["DATA"], ",")) : nothing    # nothing = all 14
const FIXED        = haskey(ENV, "FIXED") ? parse.(Int, split(ENV["FIXED"], ",")) : Int[]
const XI_FIXED     = isempty(FIXED) ? nothing : read_start(ENV["FIXED_FILE"])

# ---- Model and data: Tsit5, cells with rho * t_end > 2e4 go to AutoVern7(Rodas5P()) directly, SCTL tolerances
model = set_solver_config(apoptosis_model(); alg = Tsit5(), fallback_alg = AutoVern7(Rodas5P()),
                          stiffness_check = 2e4, saveat_mode = :saveat,
                          kwargs = (; abstol = 1e-8, reltol = 1e-12, maxiters = 10^4),
                          fallback_kwargs = (; maxiters = 10^5))
if DATA === nothing
    datamodel = data_model(model; weighted = true)
    extra_objective = pa_scsh_objective()    # -(PA + SCSH log-likelihood)
else    # subset: SCTL cells (IDs c001..c160 in the order of sctl_events.csv sorted by experiment, cell), PA, SCSH rows
    events = sort(CSV.read(joinpath(data_dir, "sctl_events.csv"), DataFrame), [:experiment, :cell])
    sctl = load_sctl()
    datamodel = data_model(model, sctl[[events.experiment[parse(Int, id[2:end])] in DATA for id in sctl.ID], :];
                           weighted = true)    # weights 1/N_s of the experiment, unchanged
    pa_all = load_pa()
    pa = (tc = pa_all.tc[[e in DATA for e in (9, 10)]], t0 = pa_all.t0[[e in DATA for e in (11, 12)]])
    scsh = load_scsh()[[e in DATA for e in CSV.read(joinpath(data_dir, "scsh.csv"), DataFrame).experiment]]
    has_pa, has_scsh = !isempty(pa.tc) || !isempty(pa.t0), !isempty(scsh)    # the core sums fail on empty sets
    extra_objective = make_extra_objective(from_optimizer_parameters) do xi
        (has_pa ? PA_loglikelihood(xi, pa; means = :gauss_hermite, nodes = 6) : zero(eltype(xi))) +
            (has_scsh ? SCSH_loglikelihood(xi, scsh) : zero(eltype(xi)))
    end
    println("DATA $DATA  SCTL cells ", length(unique(datamodel.df.ID)), "  PA tc ", length(pa.tc), " t0 ",
            length(pa.t0), "  SCSH rows ", length(scsh))
end

# ---- Parameters in the coordinates of the optimizer (entry 22 = log alpha), their bounds, start clamped 1e-8 inside.
#      NoLimits takes the start on the natural scale, exp(theta_0).
parameter_axes = getaxes(get_params(datamodel; scale = :untransformed))
lower, upper = ComponentArray(theta_lb, parameter_axes), ComponentArray(theta_ub, parameter_axes)
start_file = joinpath(data_dir, "start_points_600", "start_$START.txt")
println("start $(basename(start_file))"); flush(stdout)
theta_0 = ComponentArray(clamp_inside(to_optimizer_parameters(read_start(start_file))), parameter_axes)
# FIXED: NoLimits constants (natural scale, exp of the optimizer coordinates), theta_0 holds the same values there. The
# optimizer state holds the free entries (in the order of xi), full_theta puts them back into the 35-vector.
const FREE = setdiff(1:35, FIXED)
isempty(FIXED) || (theta_0[FIXED] .= to_optimizer_parameters(XI_FIXED)[FIXED])
constants = NamedTuple(propertynames(theta_0)[j] => exp(to_optimizer_parameters(XI_FIXED)[j]) for j in FIXED)
full_theta(u) = isempty(FIXED) ? u : (theta = to_optimizer_parameters(XI_FIXED); theta[FREE] = collect(u); theta)
isempty(FIXED) || println("FIXED ", FIXED, " at ", basename(ENV["FIXED_FILE"]), ": ", constants)

# ---- FOCEI: InteriorPointBFGS outer optimizer, trust-region Gauss-Newton inner solve, warm starts committed at accepted
#      iterates, inner multistart at the start and at every 10th accepted iterate (seeded per cell)
focei(iterations, callback) =
    FOCEI(; optimizer = IPBFGS(), optim_kwargs = (; maxiters = iterations, callback), lb = lower, ub = upper,
          precondition = false, inner_grad_tol = 1e-4, multistart_n = 0, multistart_k = 0,
          inner_optimizer = NewtonInner(; curvature = FisherInformationCurvature(true), x_abstol = 1e-10,
                                        maxiters = 1000, globalization = :trust_region),
          warm_starts = AcceptedWarmStarts(; multistart_every = 10, initial_multistart = true, refresh = false,
                                           seed = 0))
start_time = time()
mkpath(OUTPUT)
trace_file = open(joinpath(OUTPUT, "trace_$START.csv"), "w")    # one line per iteration
function log_iteration(state, objective)
    elapsed = time() - start_time
    println(trace_file, join([state.iter; elapsed; objective; from_optimizer_parameters(full_theta(state.u))], ","))
    flush(trace_file)
    println("iteration ", state.iter, "  objective ", objective, "  ", round(elapsed; digits = 1), " s"); flush(stdout)
    false
end

# ---- Fit
result = isempty(FIXED) ?
    fit_model(datamodel, focei(ITERATIONS, log_iteration); extra_objective, theta_0_untransformed = exp.(theta_0),
              rng = Xoshiro(1)) :
    fit_model(datamodel, focei(ITERATIONS, log_iteration); extra_objective, theta_0_untransformed = exp.(theta_0),
              rng = Xoshiro(1), constants)
theta_hat, objective_hat = full_theta(result.result.raw.x), result.result.raw.f

# ---- Results
xi_hat = from_optimizer_parameters(theta_hat)
println("objective ", objective_hat, "  time ", round(time() - start_time; digits = 1), " s\nparameter estimate ", xi_hat)
close(trace_file)
write(joinpath(OUTPUT, "parameter_estimate_$START.txt"), join(xi_hat, "\n") * "\n")
write(joinpath(OUTPUT, "random_effect_modes_$START.csv"),
      join((join(b, ",") for b in cell_b(datamodel, result, xi_hat)), "\n") * "\n")
