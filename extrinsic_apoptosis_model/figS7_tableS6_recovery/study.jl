# Apoptosis parameter-recovery study (Figure S7, Table S6): one Julia process per dataset and start, or per sandwich step.
#   julia -t 8 --project=../../MixedEffectDataIntegration study.jl
# Design: 100 datasets (DATASET = 1..100, the seed of simulate_data), per dataset 10 fits of the weighted model:
# start 1 is the truth start (diagnostic only, never selected), starts 2..10 are Latin hypercube starts of the dataset.
# Then sandwich intervals are computed at the best (lowest final objective) of starts 2..10. run_local.sh runs this design.
# Environment variables
#   DATASET     dataset d = seed of simulate_data
#   START       start index k in 1..STARTS (default 1): k = 1 starts at the true log_xi (data/true_parameters.txt, the weighted all-data
#               estimate rounded to 2 decimals; entry 22 = logit(alpha / lin_alpha_max)); k >= 2 starts at row k - 1 of the
#               Latin hypercube design of STARTS - 1 starts in the bounds of the multistart (seed 10^6 + DATASET)
#   STARTS      number of starts per dataset (default 10)
#   ITERATIONS  maximal iterations of first-order conditional estimation with interaction (FOCEI) per start (default 1000)
#   SANDWICH    k > 0: no fit. Sandwich intervals at the best (lowest final objective) of the finished starts
#               SANDWICH_FIRST ... k of the dataset, written to OUTPUT/d<ddd>/sandwich/
#   SANDWICH_FIRST  first start considered by the sandwich step (default 1). The reported intervals use starts 2..10.
#   SANDWICH_X_ABSTOL  x_abstol of the exact-Hessian inner Newton solve of the sandwich step (default 0.0). The reported
#               intervals were computed with 1e-10 (g_abstol 1e-10 unchanged); run_local.sh sets 1e-10.
#   OUTPUT      root of the outputs (default results/raw next to this file; not shipped)
# The fit is that of the multistart: FOCEI with the InteriorPointBFGS optimizer, Newton trust-region inner solve, warm starts
# with a multistart every 10th iterate, single-cell time-lapse (SCTL) solver Tsit5 with Rodas5P fallback, population-average
# (PA) means by Gauss-Hermite quadrature with 6 nodes, single-cell snapshot (SCSH) data, bounds theta_lb/theta_ub. The first
# stop of the optimizer is accepted, the result is the last iterate. The dataset is written once to OUTPUT/d<ddd>/data/ (to a
# temporary folder, then renamed, so parallel tasks never read a half-written file), results to OUTPUT/d<ddd>/start<k>/
#   trace.csv     one line per iteration (iteration, time, objective, xi), written while the fit runs
#   starts.csv    status, objective, iterations, time (s), estimate (35 entries), stop status and message of the start
#   parameter_estimate.txt, random_effect_modes.csv   estimate and modes per cell of the start
#   errors.csv    parameter, truth, parameter_estimate, error = parameter_estimate - truth in log_xi (entry 22 = logit(alpha /
#                 lin_alpha_max)). objective = NaN and stop = error if the start finished with no finite objective (counts as done).
#   intervals.csv (sandwich step) standard error of the sandwich H^-1 M H^-1 and 95 % Wald interval in log_xi
# collect_results.py condenses these outputs into results/starts_final.csv and results/intervals.csv, coverage.py and
# plot_recovery.py then give the coverage tables and the figure.
using MixedEffectDataIntegration
using MixedEffectDataIntegration.ExtrinsicApoptosis
using MixedEffectDataIntegration.ExtrinsicApoptosis: load_sctl, load_pa, load_scsh
using NoLimits: set_solver_config, get_params, fit_model, FOCEI, NewtonInner, FisherInformationCurvature,
                ExactHessianCurvature, AcceptedWarmStarts
using InteriorPointBFGS: IPBFGS
using OrdinaryDiffEq: Tsit5, AutoVern7, Rodas5P
using ComponentArrays: ComponentArray, getaxes
using LinearAlgebra: Symmetric
using Random: Xoshiro, randperm
using CSV, DataFrames

const DATASET    = parse(Int, ENV["DATASET"])
const TRUTH      = joinpath(@__DIR__, "data", "true_parameters.txt")
const START      = parse(Int, get(ENV, "START", "1"))
const STARTS     = parse(Int, get(ENV, "STARTS", "10"))
const ITERATIONS = parse(Int, get(ENV, "ITERATIONS", "1000"))
const SANDWICH   = parse(Int, get(ENV, "SANDWICH", "0"))
const SANDWICH_FIRST = parse(Int, get(ENV, "SANDWICH_FIRST", "1"))
const SANDWICH_X_ABSTOL = parse(Float64, get(ENV, "SANDWICH_X_ABSTOL", "0.0"))
const OUTPUT     = get(ENV, "OUTPUT", joinpath(@__DIR__, "results", "raw"))
1 <= START <= STARTS || error("START $START outside 1:STARTS")

const log_xi_true = parse.(Float64, filter(!isempty, readlines(TRUTH)))
length(log_xi_true) == 35 || error("TRUTH $TRUTH: 35 entries expected")
println("truth ", basename(TRUTH)); flush(stdout)

const NAMES = [["log_KDR", "log_KDL", "log_kF", "log_koF", "log_k55", "log_kcis", "log_ktr55", "log_ktr43", "log_kin",
                "log_kbid", "log_kpr", "log_R0_CD95", "log_R0_wt", "log_FADD0", "log_p55_0", "log_BID0", "log_PrER0_CD95",
                "log_PrER0_wt", "log_PrNES0_CD95", "log_PrNES0_wt", "log_V", "logit_alpha", "log_sG", "log_sC"];
               ["log_D$k" for k in 1:11]]

# ---- Model, FOCEI and data of the dataset
model = set_solver_config(apoptosis_model(); alg = Tsit5(), fallback_alg = AutoVern7(Rodas5P()), stiffness_check = 2e4,
                          saveat_mode = :saveat, kwargs = (; abstol = 1e-8, reltol = 1e-12, maxiters = 10^4),
                          fallback_kwargs = (; maxiters = 10^5))
focei(iterations, callback, lower, upper) =
    FOCEI(; optimizer = IPBFGS(), optim_kwargs = (; maxiters = iterations, callback), lb = lower, ub = upper,
          precondition = false, inner_grad_tol = 1e-4, multistart_n = 0, multistart_k = 0,
          inner_optimizer = NewtonInner(; curvature = FisherInformationCurvature(true), x_abstol = 1e-10,
                                        maxiters = 1000, globalization = :trust_region),
          warm_starts = AcceptedWarmStarts(; multistart_every = 10, initial_multistart = true, refresh = false, seed = 0))
const focei_exact = FOCEI(; inner_grad_tol = 1e-10, multistart_n = 0, multistart_k = 0,
                          inner_optimizer = NewtonInner(; curvature = ExactHessianCurvature(), g_abstol = 1e-10,
                                                        x_abstol = SANDWICH_X_ABSTOL, maxiters = 100, globalization = :trust_region))

# Latin hypercube design of n starts in theta_lb, theta_ub (35 columns): per parameter a random permutation of the n strata
# and a uniform position within each stratum, from Xoshiro(seed). Rows are theta, entry 22 = log alpha.
function lhs_starts(n, seed)
    rng = Xoshiro(seed)
    U = reduce(hcat, [(randperm(rng, n) .- rand(rng, n)) ./ n for _ in 1:35])
    theta_lb' .+ U .* (theta_ub .- theta_lb)'
end

root = joinpath(OUTPUT, "d" * lpad(DATASET, 3, '0'))
dir = joinpath(root, SANDWICH > 0 ? "sandwich" : "start$START")
mkpath(dir)
data_dir_sim = joinpath(root, "data")
if !isdir(data_dir_sim)    # write once: temporary folder, then rename (fails if another task was faster)
    data = simulate_data(DATASET; log_xi = log_xi_true)
    println("dataset $DATASET: redrawn cells without event ", data.truth.n_no_event); flush(stdout)
    tmp = mktempdir(root; cleanup = false)
    write_data(tmp, data)
    try
        mv(tmp, data_dir_sim)
    catch
        rm(tmp; recursive = true, force = true)
    end
end
read(joinpath(data_dir_sim, "true_parameters.txt"), String) == join(log_xi_true, "\n") * "\n" ||
    error("$data_dir_sim/true_parameters.txt differs from TRUTH")
pa, scsh = load_pa(joinpath(data_dir_sim, "pa.csv")), load_scsh(joinpath(data_dir_sim, "scsh.csv"))
datamodel = MixedEffectDataIntegration.data_model(model, load_sctl(data_dir_sim); weighted = true)

# sandwich H^-1 M H^-1 (Hessian columns of the FOCEI objective plus the PA/SCSH part, meat of the per-cell scores)
function write_intervals(file, xi_hat, b_hat; best = "")
    t0 = time()
    H = focei_hessian_columns(datamodel, focei_exact, xi_hat, b_hat, 1:35)
    H = (H .+ H') ./ 2 .+ extra_hessian(xi_hat, pa, scsh)
    M = sandwich_meat(datamodel, focei_exact, xi_hat, b_hat, pa, scsh)
    se = sandwich_se(H, M)
    CSV.write(file, DataFrame(parameter = NAMES, truth = log_xi_true, parameter_estimate = xi_hat, standard_error = se,
                              lower = xi_hat .- 1.96 .* se, upper = xi_hat .+ 1.96 .* se, best = best))
    println("intervals ", file, "  ", round(time() - t0; digits = 1), " s")
end

if SANDWICH > 0
    runs = [joinpath(root, "start$k") for k in SANDWICH_FIRST:SANDWICH]
    open_runs = filter(r -> !isfile(joinpath(r, "errors.csv")), runs)
    isempty(open_runs) || error("sandwich: starts not finished: ", join(basename.(open_runs), " "))
    F = [first(CSV.read(joinpath(r, "errors.csv"), DataFrame).objective) for r in runs]
    k = argmin(replace(F, NaN => Inf))
    isfinite(F[k]) || error("sandwich: no start with a finite objective")
    println("sandwich at ", basename(runs[k]), " objective ", F[k], " (objective of all starts ", F, ")")
    xi_hat = parse.(Float64, readlines(joinpath(runs[k], "parameter_estimate.txt")))
    b_hat = [parse.(Float64, split(line, ",")) for line in readlines(joinpath(runs[k], "random_effect_modes.csv"))]
    write_intervals(joinpath(dir, "intervals.csv"), xi_hat, b_hat; best = basename(runs[k]))
    println("max RSS ", round(Sys.maxrss() / 2^30; digits = 2), " GiB")
    exit(0)
end

extra_objective = pa_scsh_objective(pa, scsh; pa_means = :gauss_hermite, pa_nodes = 6)
parameter_axes = getaxes(get_params(datamodel; scale = :untransformed))
lower, upper = ComponentArray(theta_lb, parameter_axes), ComponentArray(theta_ub, parameter_axes)

# One fit from theta_0. Returns the objective, theta_hat, iterations, stop status, result.
const trace_file = open(joinpath(dir, "trace.csv"), "w")
const start_time = time()
function fit_start(theta_0)
    theta_0 = ComponentArray(clamp_inside(theta_0), parameter_axes)
    iterations = Ref(0)
    function callback(state, value)
        iterations[] = state.iter
        println(trace_file, join([state.iter; time() - start_time; value; from_optimizer_parameters(state.u)], ",")); flush(trace_file)
        println("iteration ", state.iter, "  objective ", value, "  ", round(time() - start_time; digits = 1), " s"); flush(stdout)
        false
    end
    result = fit_model(datamodel, focei(ITERATIONS, callback, lower, upper); extra_objective,
                       theta_0_untransformed = exp.(theta_0), rng = Xoshiro(1))
    raw = result.result.raw
    raw.f, collect(raw.x), iterations[], hasproperty(raw, :status) ? raw.status : :unknown, result
end

starts = START == 1 ? reshape(to_optimizer_parameters(log_xi_true), 1, :) :
         lhs_starts(STARTS - 1, 10^6 + DATASET)[(START - 1):(START - 1), :]
starts_file = joinpath(dir, "starts.csv")
write(starts_file, join(["start", "status", "objective", "iterations", "time", "xi_" .* string.(1:35)..., "stop", "message"], ",") * "\n")
best = (F = Inf, theta = fill(NaN, 35), result = nothing, start = 0, iterations = 0, stop = :none)
for k in axes(starts, 1)
    t0 = time()
    row = try
        F, theta, iterations, stop, result = fit_start(starts[k, :])
        isfinite(F) && F < best.F && (global best = (; F, theta, result, start = k, iterations, stop))
        [k, "ok", F, iterations, time() - t0, from_optimizer_parameters(theta)..., stop, ""]
    catch err
        println(stderr, "start $k failed: ", sprint(showerror, err, catch_backtrace()))
        [k, "error", NaN, 0, time() - t0, fill(NaN, 35)..., "", replace(first(split(sprint(showerror, err), "\n")), r"[,\"]" => " ")]
    end
    open(io -> println(io, join(row, ",")), starts_file, "a")
    println("start $k: ", row[2], " objective ", row[3], " iterations ", row[4], " ", round(row[5]; digits = 1), " s"); flush(stdout)
end
if best.start == 0    # mark the task as done (no finite objective), the sandwich step skips it
    CSV.write(joinpath(dir, "errors.csv"), DataFrame(parameter = NAMES, truth = log_xi_true, parameter_estimate = NaN, error = NaN,
                                                     objective = NaN, iterations = 0, stop = "error"))
    error("no start finished with a finite objective")
end
xi_hat = from_optimizer_parameters(best.theta)
b_hat = cell_b(datamodel, best.result, xi_hat)
write(joinpath(dir, "parameter_estimate.txt"), join(xi_hat, "\n") * "\n")
write(joinpath(dir, "random_effect_modes.csv"), join((join(v, ",") for v in b_hat), "\n") * "\n")
errors = DataFrame(parameter = NAMES, truth = log_xi_true, parameter_estimate = xi_hat,
                   error = xi_hat .- log_xi_true, objective = best.F, iterations = best.iterations, stop = string(best.stop))
CSV.write(joinpath(dir, "errors.csv"), errors)
println("best start ", best.start, " objective ", best.F, "  max |error| ", maximum(abs, errors.error))

println("max RSS ", round(Sys.maxrss() / 2^30; digits = 2), " GiB")
