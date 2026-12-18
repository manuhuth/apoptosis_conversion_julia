# Conversion simulation study (Table S4, Figure S4): one task = one simulated dataset, one data combination and one noise factor.
#   DATASET=1 SCENARIO=SCTL_PA_SCSH NOISE_FACTOR=1 julia -t 1 --project=../../MixedEffectDataIntegration study.jl
# All tasks (100 datasets x 3 noise factors x 7 data combinations = 2100 tasks): ./run_local.sh
# Environment variables
#   DATASET     dataset d = seed of simulate_data
#   SCENARIO    SCTL_PA_SCSH, PA_SCSH, SCTL_SCSH, SCTL_PA, SCTL, PA or SCSH. SCSH (snapshot data only) is appended last,
#               so the event seed Xoshiro(100 + k) of scenario k stays the same (SCSH: k = 7)
#   OUTPUT      root of the per-task outputs (default tasks/ next to this script)
#   NOISE_FACTOR  factor f on all noise standard deviations of data and likelihood (0.06, 0.03, 0.001), default 1; the
#               study uses 1, 2, 4 with the same dataset seeds and the same standard normal draws scaled by f. Outputs go
#               to OUTPUT/noise_<NOISE_FACTOR as given>/d<ddd>/<SCENARIO>/
# Every task fits the scenario from 20 Latin hypercube starts per dataset (lhs_starts below, seed 10^6 + d, the same
# starts in all scenarios of a dataset), 1000 iterations per start. Simulates dataset d
# (ConversionReaction.simulate_data(d)), fits the starts in sequence and writes to OUTPUT/noise_<f>/d<ddd>/<SCENARIO>/
#   starts.csv     per start status (ok or error), objective, iterations, time (seconds, including compilation for the
#                  first start), estimate, InteriorPointBFGS stop status, error message. Written after each start.
#   intervals.csv  best start: estimate, standard error, 95 % Wald interval (function intervals for the parameters
#                  at a bound or not in the objective). SCTL scenarios: sandwich H^-1 M H^-1;
#                  SCTL alone also standard_error_inverse_hessian = H^-1 standard errors of the unweighted objective
#                  (H_w^-1 / N, the weighted objective is the unweighted one / N). PA, PA_SCSH and SCSH: inverse observed
#                  Hessian over the parameters that enter the objective (s, tau, D_3 do not, standard error = Inf).
#   errors.csv     relative prediction errors at the best start, with the simulated dataset as data.
#   random_effect_modes_best.csv     modes per cell of the best start (SCTL scenarios).
# The scenario SCTL_PA_SCSH also writes the dataset to OUTPUT/noise_<f>/d<ddd>/data/ (write_data).
# The per-task files are aggregated by collect.jl into results/*.csv; they are not shipped.
using MixedEffectDataIntegration.ConversionReaction
using MixedEffectDataIntegration.ConversionReaction: x2_mean_variance, event_time, t_event_cap
using NoLimits: set_solver_config, get_params, fit_model, FOCEI, NewtonInner, FisherInformationCurvature,
                ExactHessianCurvature, AcceptedWarmStarts
using InteriorPointBFGS: IPBFGS, ipbfgs
using ForwardDiff: gradient
using OrdinaryDiffEq: Tsit5
using ComponentArrays: ComponentArray, getaxes
using LinearAlgebra: Symmetric, diag, eigvals, isposdef
using Random: Xoshiro, randperm
using Statistics: mean, quantile
using CSV, DataFrames

const SCENARIOS = ["SCTL_PA_SCSH", "PA_SCSH", "SCTL_SCSH", "SCTL_PA", "SCTL", "PA", "SCSH"]
const NAMES = ["log_k1", "log_k2", "log_s", "log_tau", "log_D1", "log_D2", "log_D3"]
const NSTARTS = 20                   # starts per dataset and scenario
const ITERATIONS = 1000              # maximal iterations per start
const OUTPUT = get(ENV, "OUTPUT", joinpath(@__DIR__, "tasks"))
const NOISE_TAG = get(ENV, "NOISE_FACTOR", "1")
const NOISE_FACTOR = parse(Float64, NOISE_TAG)
const NODES = 12                     # Gauss-Hermite nodes per dimension for PA and SCSH
const BOUND_TOL = 1e-3               # estimate within this distance (log scale) of a bound counts as at the bound

# ---- Model, first-order conditional estimation with interaction (FOCEI) of fits/fit_conversion_one_start.jl, FOCEI with
#      exact inner solve for the Hessian and the scores
model = set_solver_config(conversion_model(); alg = Tsit5(), saveat_mode = :saveat,
                          kwargs = (; abstol = 1e-12, reltol = 1e-12))
focei(iterations, callback, lower, upper) =
    FOCEI(; optimizer = IPBFGS(), optim_kwargs = (; maxiters = iterations, callback), lb = lower, ub = upper,
          precondition = false, inner_grad_tol = 1e-4, multistart_n = 0, multistart_k = 0,
          inner_optimizer = NewtonInner(; curvature = FisherInformationCurvature(true), x_abstol = 1e-10,
                                        maxiters = 1000, globalization = :trust_region),
          warm_starts = AcceptedWarmStarts(; multistart_every = 10, initial_multistart = true, refresh = false,
                                           seed = 0))
const focei_exact = FOCEI(; inner_grad_tol = 1e-10, multistart_n = 0, multistart_k = 0,
                          inner_optimizer = NewtonInner(; curvature = ExactHessianCurvature(), g_abstol = 1e-10,
                                                        x_abstol = 0.0, maxiters = 100, globalization = :trust_region))

# Latin hypercube design of n starts in the bounds theta_lb, theta_ub (as start_points_200.csv): per parameter a
# random permutation of the n strata and a uniform position within each stratum, from Xoshiro(seed). n x 7.
function lhs_starts(n, seed)
    rng = Xoshiro(seed)
    U = reduce(hcat, [(randperm(rng, n) .- rand(rng, n)) ./ n for _ in 1:7])
    theta_lb' .+ U .* (theta_ub .- theta_lb)'
end

# Data of a scenario: DataModel of the SCTL data (always built, for the parameter axes), extra objective or nothing.
function setup(sctl, pa, scsh, scenario)
    used = split(scenario, "_")
    datamodel = data_model(model; weighted = true, sctl)
    pa_used, scsh_used = "PA" in used ? pa : nothing, "SCSH" in used ? scsh : nothing
    extra = pa_used === nothing && scsh_used === nothing ? nothing :
            pa_scsh_objective(pa_used, scsh_used; nodes = NODES)
    (; used, datamodel, extra, pa = pa_used, scsh = scsh_used)
end

# One fit from theta_0 as fits/fit_conversion_one_start.jl. Returns the objective, estimate, iterations, modes (SCTL) or []
# and the InteriorPointBFGS stop status (:first_order, :step, :maxiters, ...).
function fit_start(problem, theta_0)
    parameter_axes = getaxes(get_params(problem.datamodel; scale = :untransformed))
    lower, upper = ComponentArray(theta_lb, parameter_axes), ComponentArray(theta_ub, parameter_axes)
    theta_0 = clamp_inside(theta_0)
    iterations = Ref(0)
    if "SCTL" ∉ problem.used
        objective = theta -> problem.extra(exp.(theta))
        result = ipbfgs(theta -> (objective(theta), gradient(objective, theta)), theta_0, theta_lb, theta_ub,
                        IPBFGS(; maxiters = ITERATIONS); callback = s -> (iterations[] = s.iter; false))
        return result.f, collect(result.x), iterations[], Vector{Float64}[], result.status
    end
    callback(state, value) = (iterations[] = state.iter; false)
    result = fit_model(problem.datamodel, focei(ITERATIONS, callback, lower, upper); extra_objective = problem.extra,
                       theta_0_untransformed = exp.(ComponentArray(theta_0, parameter_axes)), rng = Xoshiro(1))
    raw = result.result.raw
    theta_hat = collect(raw.x)
    stop = hasproperty(raw, :status) ? raw.status : :unknown
    raw.f, theta_hat, iterations[], cell_b(problem.datamodel, result, theta_hat), stop
end

# Standard errors at theta (see top) over the parameters I that enter the objective and are not at a bound: H and M
# restricted to I (the estimates at a bound held fixed). The standard error is NaN at a bound, Inf for a parameter that
# does not enter the objective (s, tau, D_3 without SCTL data), NaN where the diagonal of the inverse is not positive
# (H[I, I] not positive definite). Returns the table of intervals.
function intervals(problem, theta, b; truth = log_xi_true)
    at_bound = (theta .- theta_lb .< BOUND_TOL) .| (theta_ub .- theta .< BOUND_TOL)
    if "SCTL" in problem.used
        H = focei_hessian_columns(problem.datamodel, focei_exact, theta, b)
        H = (H .+ H') ./ 2
        problem.extra === nothing || (H .+= extra_hessian(problem.extra, theta))
        M = sandwich_meat(problem.datamodel, focei_exact, theta, b, problem.pa, problem.scsh; nodes = NODES)
        method = "sandwich"
    else
        H = extra_hessian(problem.extra, theta)
        method = "inverse_hessian"
    end
    I = findall(j -> any(!=(0), H[:, j]) && !at_bound[j], 1:7)
    se_from(variances) = [v > 0 ? sqrt(v) : NaN for v in variances]
    se = [any(!=(0), H[:, j]) ? NaN : Inf for j in 1:7]
    se_hinv = fill(NaN, 7)
    H_inverse = inv(Symmetric(H[I, I]))
    if method == "sandwich"
        se[I] = se_from(diag(sandwich_covariance(H[I, I], M[I, I])))
        # SCTL alone: H^-1 of the unweighted objective, which is N times the weighted one (N cells)
        problem.used == ["SCTL"] && (se_hinv[I] = se_from(diag(H_inverse) ./ length(b)))
    else
        se[I] = se_from(diag(H_inverse))
    end
    DataFrame(parameter_index = 1:7, parameter = NAMES, true_value = truth, estimate = theta, standard_error = se,
              lower = theta .- 1.96 .* se, upper = theta .+ 1.96 .* se, method = method,
              standard_error_inverse_hessian = se_hinv, at_bound = at_bound,
              hessian_positive_definite = isposdef(Symmetric(H[I, I])),
              hessian_smallest_eigenvalue = minimum(eigvals(Symmetric(H[I, I]))))
end

# Relative prediction errors ||m - d|| / ||d|| of Figure 4 at theta: SCTL mean
# s E[x2] against the mean of the measurements per time, event percentiles (10, 25, 50, 75, 90 %) of 1e5 simulated
# cells (seed Xoshiro(100 + k) for scenario k, as for the curves of Figure 4) against those of the measured event times, PA mean
# E[x2] and SCSH variance + noise_sd^2 (0.06^2 at noise factor 1) against the data, event noise sd. Moments by
# Gauss-Hermite with 12 nodes.
function prediction_errors(theta, scenario, sctl, events, pa, scsh; sd = 0.06)
    relative_error(model, data) = sqrt(sum(abs2, model .- data)) / sqrt(sum(abs2, data))
    used = split(scenario, "_")
    s = exp(theta[3])
    sctl_mean = combine(groupby(sctl, :time; sort = true), :x2 => mean => :m)
    m, _ = x2_mean_variance(theta, sctl_mean.time; nodes = NODES)
    # simulated event times as curves.jl: all cells first, then the event noise of each cell with a crossing
    rng = Xoshiro(100 + findfirst(==(scenario), SCENARIOS))
    cells = [theta[[1, 2, 4]] .+ sqrt.(exp.(theta[5:7])) .* randn(rng, 3) for _ in 1:100_000]
    T = map(cells) do c
        t = event_time(exp(c[1]), exp(c[2]), s, exp(c[3]))
        t < t_event_cap ? min(t + sd * randn(rng), t_event_cap) : t_event_cap
    end
    p = [0.1, 0.25, 0.5, 0.75, 0.9]
    m_pa, _ = x2_mean_variance(theta, pa.ts; nodes = NODES)
    _, V = x2_mean_variance(theta, scsh.ts; nodes = NODES)
    DataFrame(data = ["SCTL", "event", "PA", "SCSH"], used = ["SCTL" in used, "SCTL" in used, "PA" in used, "SCSH" in used],
              relative_error = [relative_error(s .* m, sctl_mean.m), relative_error(quantile(T, p), quantile(events.T, p)),
                           relative_error(m_pa, pa.y), relative_error(V .+ scsh.noise_sd^2, scsh.C)])
end

# Intervals and prediction errors at the best start, each step logged and caught.
function evaluate_best(dir, problem, best, scenario, sctl, events, pa, scsh)
    try
        t = @elapsed table = intervals(problem, best.theta, best.b)
        CSV.write(joinpath(dir, "intervals.csv"), table)
        println("intervals ($(table.method[1])) in ", round(t; digits = 1), " s")
        println(table)
    catch err
        println(stderr, "intervals failed: ", sprint(showerror, err, catch_backtrace()))
    end
    try
        CSV.write(joinpath(dir, "errors.csv"), prediction_errors(best.theta, scenario, sctl, events, pa, scsh;
                                                                 sd = scsh.noise_sd))
    catch err
        println(stderr, "prediction errors failed: ", sprint(showerror, err, catch_backtrace()))
    end
    isempty(best.b) || write(joinpath(dir, "random_effect_modes_best.csv"), join((join(v, ",") for v in best.b), "\n") * "\n")
end

function study(dataset, scenario)
    scenario in SCENARIOS || error("SCENARIO $scenario: use one of $SCENARIOS")
    f = NOISE_FACTOR
    root = joinpath(OUTPUT, "noise_$NOISE_TAG", "d" * lpad(dataset, 3, '0'))
    dir = joinpath(root, scenario)
    mkpath(dir)
    data = simulate_data(dataset; noise_factor = f)
    scenario == "SCTL_PA_SCSH" && write_data(joinpath(root, "data"), data)
    pa, scsh = pa_data(data.pa), scsh_data(data.scsh; sigma = 0.001 * f, noise_sd = 0.06 * f)
    problem = setup(sctl_long(data.sctl, data.events; sd = 0.06 * f), pa, scsh, scenario)
    starts = lhs_starts(NSTARTS, 10^6 + dataset)
    starts_file = joinpath(dir, "starts.csv")
    write(starts_file, join(["start", "status", "objective", "iterations", "time_seconds", "xi_" .* string.(1:7)..., "stop", "message"], ",") * "\n")
    best = (F = Inf, theta = fill(NaN, 7), b = Vector{Float64}[], start = 0)
    for k in 1:NSTARTS
        t0 = time()
        row = try
            F, theta, iterations, b, stop = fit_start(problem, starts[k, :])
            isfinite(F) && F < best.F && (best = (; F, theta, b, start = k))
            [k, "ok", F, iterations, time() - t0, theta..., stop, ""]
        catch err
            println(stderr, "start $k failed: ", sprint(showerror, err, catch_backtrace()))
            message = replace(first(split(sprint(showerror, err), "\n")), r"[,\"]" => " ")
            [k, "error", NaN, 0, time() - t0, fill(NaN, 7)..., "", message]
        end
        open(io -> println(io, join(row, ",")), starts_file, "a")
        println("start $k: ", row[2], " objective ", row[3], " iterations ", row[4], " stop ", row[13], " ",
                round(row[5]; digits = 1), " s")
        flush(stdout)
    end
    best.start == 0 && error("no start finished with a finite objective")
    println("best start ", best.start, " objective ", best.F)
    evaluate_best(dir, problem, best, scenario, data.sctl, data.events, pa, scsh)
end

study(parse(Int, ENV["DATASET"]), ENV["SCENARIO"])
