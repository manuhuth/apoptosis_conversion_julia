# Shared setup of the Figure S1 scripts for the extrinsic apoptosis model (included, not run alone).
# Objective as in the apoptosis fit script of the package: first-order conditional estimation with interaction (FOCEI)
# for the single-cell time-lapse (SCTL) data (weighted, each cell 1/N_s), population-average (PA) and single-cell
# snapshot (SCSH) data as the extra objective. Coordinates are the optimizer parameters theta (entry 22 = log alpha).
# The check point is data/theta_apoptosis_check_point.txt (35 values).
# The SCTL part is split into the 8 experiments (one DataModel each), so that every experiment is a dataset
# of its own (datasets 1 to 8).
using MixedEffectDataIntegration.ExtrinsicApoptosis
const EA = ExtrinsicApoptosis
import NoLimits
using NoLimits: set_solver_config, get_params, FOCEI, NewtonInner, FisherInformationCurvature, ExactHessianCurvature,
                AcceptedWarmStarts, DataModel
using InteriorPointBFGS: IPBFGS
using OrdinaryDiffEq: Tsit5, AutoVern7, Rodas5P, Vern9
using ComponentArrays: ComponentArray, getaxes
using ForwardDiff, Printf, CSV, DataFrames, LinearAlgebra, Statistics
using SciMLBase: EnsembleThreads
using Random: Xoshiro

const script_dir = @__DIR__          # folder of the scripts; inputs in data/
const theta_file = joinpath(script_dir, "data", "theta_apoptosis_check_point.txt")
read_vector(file) = parse.(Float64, readlines(file))
read_modes(file) = [parse.(Float64, split(line, ",")) for line in readlines(file)]

# ODE settings: production (apoptosis fit script) or tight (reference)
ode_settings(tight) = tight ?
    (; alg = Vern9(), fallback_alg = AutoVern7(Rodas5P()), stiffness_check = 2e4, saveat_mode = :saveat,
       kwargs = (; abstol = 1e-14, reltol = 1e-13, maxiters = 10^6)) :
    (; alg = Tsit5(), fallback_alg = AutoVern7(Rodas5P()), stiffness_check = 2e4, saveat_mode = :saveat,
       kwargs = (; abstol = 1e-8, reltol = 1e-12, maxiters = 10^4))

# Experiment of every cell (cells ordered by experiment and cell, as in load_sctl)
const events = sort(CSV.read(joinpath(EA.data_dir, "sctl_events.csv"), DataFrame), [:experiment, :cell])
const cell_experiment = events.experiment

function experiment_datamodels(model)
    df = EA.load_sctl()
    ids = unique(df.ID)
    [DataModel(model, df[in.(df.ID, Ref(Set(ids[cell_experiment .== e]))), :]; primary_id = :ID, time_col = :t,
               weights = :w) for e in 1:8]
end

# FOCEI method. production: settings of the apoptosis fit script (Gauss-Newton trust-region inner solve, gradient
# tolerance 1e-4). tight: the same inner solve to |grad| 1e-9 (no step criterion), so that every evaluation of a
# finite difference is at its own mode up to the noise of the ODE solution.
function focei_method(lower, upper; tight)
    inner = NewtonInner(; curvature = FisherInformationCurvature(true), x_abstol = tight ? 0.0 : 1e-10,
                        g_abstol = tight ? 1e-9 : 1e-8, maxiters = 1000, globalization = :trust_region)
    FOCEI(; optimizer = IPBFGS(), optim_kwargs = (; maxiters = 0), lb = lower, ub = upper, precondition = false,
          inner_grad_tol = tight ? 1e-9 : 1e-4, multistart_n = 0, multistart_k = 0, inner_optimizer = inner,
          warm_starts = AcceptedWarmStarts(; multistart_every = 10, initial_multistart = true, refresh = false, seed = 0))
end

# NoLimits takes the natural parameters exp(theta) (all fixed effects have scale = :log), gradients are mapped back.
# Evaluator of one DataModel: value and value + gradient of the FOCEI objective at theta, inner solve
# warm-started at the modes eta (one vector per cell of this DataModel, on the eta scale of NoLimits).
struct SCTLEvaluator
    dm::Any
    batches::Any
    constants::Any
    ll_cache::Any
    kw::Any
end
function SCTLEvaluator(dm, method)
    _, batches, constants = NoLimits._build_re_batch_infos(dm, NamedTuple())
    inner = NoLimits._resolve_inner_options(method.inner, dm)
    ms = NoLimits._resolve_multistart_options(method.multistart, inner)
    ll_cache = NoLimits.build_ll_cache(dm; ode_args = (), ode_kwargs = NamedTuple(), serialization = EnsembleThreads(),
                                       force_saveat = true)
    kw = (; inner, hessian = method.hessian, cache_opts = method.cache, multistart = ms, rng = Xoshiro(1),
          hmode = NoLimits._FOCEIHess(true))
    SCTLEvaluator(dm, batches, constants, ll_cache, kw)
end
function warm_cache(ev::SCTLEvaluator, eta)
    c = NoLimits._init_laplace_eval_cache(length(ev.batches), Float64)
    c.warm = [copy(eta[only(info.inds)]) for info in ev.batches]
    c
end
sctl_value(ev::SCTLEvaluator, theta, eta) =
    NoLimits._laplace_objective_only(ev.dm, ev.batches, exp.(theta), ev.constants, ev.ll_cache, warm_cache(ev, eta);
                                    ev.kw...)
function sctl_value_gradient(ev::SCTLEvaluator, theta, eta)
    F, g, _ = NoLimits._laplace_objective_and_grad(ev.dm, ev.batches, exp.(theta), ev.constants, ev.ll_cache,
                                                   warm_cache(ev, eta); ev.kw...)
    F, collect(g) .* exp.(collect(theta))
end
# Modes after the inner solve at theta (eta scale), one per cell
function sctl_modes(ev::SCTLEvaluator, theta, eta)
    c = warm_cache(ev, eta)
    NoLimits._laplace_objective_only(ev.dm, ev.batches, exp.(theta), ev.constants, ev.ll_cache, c; ev.kw...)
    [collect(c.bstar_cache.b_star[k]) for k in eachindex(ev.batches)]
end

# Model, data models and coordinates
function apoptosis_setup(; tight = false)
    model = set_solver_config(EA.apoptosis_model(); ode_settings(tight)...)
    full = EA.data_model(model; weighted = true)
    axs = getaxes(get_params(full; scale = :untransformed))
    lower, upper = ComponentArray(EA.theta_lb, axs), ComponentArray(EA.theta_ub, axs)
    method = focei_method(lower, upper; tight)
    (; model, full, experiments = experiment_datamodels(model), axs, method)
end
