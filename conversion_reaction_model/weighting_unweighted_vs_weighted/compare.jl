# Analysis, no fits. Weighted against unweighted refit of the conversion reaction model on the dataset
# simulated_seed20261019. At the best start of each arm:
#   (1) sandwich H^-1 M H^-1 of the arm's own objective, standard error and 95 % width 2 x 1.96 x standard error on the
#       log scale
#   (2) estimates log_xi
#   (3) fit per data type: log-likelihood (SCTL weighted and unweighted, PA, SCSH) and chi2/n (PA, SCSH, SCTL
#       measurements, SCTL events at the modes), as the fit-per-data-type table of the apoptosis model. Both objectives
#       at both optima.
# Sandwich as in the package (src/ConversionReaction/uncertainty.jl): exact Newton inner solve, first-order conditional
# estimation with interaction (FOCEI) Hessian by central differences h = 1e-3, PA and SCSH by ForwardDiff. For the
# unweighted arm the datamodel is unweighted, so H, the SCTL scores and the meat belong to the unweighted objective.
# Reads  results/<arm>/{starts.csv,parameter_estimate.txt,random_effect_modes.csv} for arm in weighted, unweighted (50
#        starts each; best start = smallest objective; written by collect.py) and the package dataset
#        data/ConversionReaction/simulated_seed20261019.
# Writes results/{estimates,sandwich,log_likelihood_split,chi_squared}.csv and results/hessian_and_meat_<arm>.csv.
#   julia -t 4 --project=../../MixedEffectDataIntegration compare.jl      (from this folder; any directory works)
using MixedEffectDataIntegration, MixedEffectDataIntegration.ConversionReaction
using MixedEffectDataIntegration.ConversionReaction: load_sctl, load_pa, load_scsh, x2_moments, x2_mean_variance,
                                                    x2_closed_form, event_time, focei_gradient, focei_hessian_columns,
                                                    extra_hessian, sandwich_meat, sandwich_se, PA_loglikelihood,
                                                    SCSH_loglikelihood, pa_scsh_objective
using NoLimits: set_solver_config, FOCEI, NewtonInner, ExactHessianCurvature
using OrdinaryDiffEq: Tsit5
using CSV, DataFrames, Statistics
using LinearAlgebra: eigvals, Symmetric

const HERE = @__DIR__
const WEIGHTED = joinpath(HERE, "results", "weighted")
const UNWEIGHTED = joinpath(HERE, "results", "unweighted")
const OUT = joinpath(HERE, "results")
const DATA = joinpath(MixedEffectDataIntegration.ConversionReaction.data_dir, "simulated_seed20261019")
const NODES, SD = 12, 0.06
const NAMES = ["log_k1", "log_k2", "log_s", "log_tau", "log_D1", "log_D2", "log_D3"]
mkpath(OUT)

model = set_solver_config(conversion_model(); alg = Tsit5(), saveat_mode = :saveat,
                          kwargs = (; abstol = 1e-12, reltol = 1e-12))
focei = FOCEI(; inner_grad_tol = 1e-10, multistart_n = 0, multistart_k = 0,
              inner_optimizer = NewtonInner(; curvature = ExactHessianCurvature(), g_abstol = 1e-10,
                                            x_abstol = 0.0, maxiters = 100, globalization = :trust_region))
sctl = load_sctl(DATA)
dm = Dict("weighted" => data_model(model; weighted = true, sctl), "unweighted" => data_model(model; weighted = false, sctl))
pa, scsh = load_pa(joinpath(DATA, "pa.csv")), load_scsh(joinpath(DATA, "scsh.csv"))
extra = pa_scsh_objective(pa, scsh; nodes = NODES)
meas = CSV.read(joinpath(DATA, "sctl.csv"), DataFrame)
events = sort(CSV.read(joinpath(DATA, "sctl_events.csv"), DataFrame), :cell)

# best start of an arm: smallest objective in starts.csv, its parameter_estimate.txt and random_effect_modes.csv
function best(dir)
    s = CSV.read(joinpath(dir, "starts.csv"), DataFrame)
    r = s[argmin(s.objective), :]
    (start = r.start, row = r.start_point_row, F = r.objective, n_done = nrow(s),
     theta = parse.(Float64, filter(!isempty, readlines(joinpath(dir, "parameter_estimate.txt")))),
     b = [parse.(Float64, split(l, ",")) for l in filter(!isempty, readlines(joinpath(dir, "random_effect_modes.csv")))])
end
fits = [("weighted", best(WEIGHTED)), ("unweighted", best(UNWEIGHTED))]

est_rows, unc_rows, split_rows, chi_rows = NamedTuple[], NamedTuple[], NamedTuple[], NamedTuple[]
for (arm, fit) in fits
    theta = fit.theta
    # ---- (3) log-likelihood per data type, both objectives (modes refined from the stored ones)
    F_w, _, b = focei_gradient(dm["weighted"], focei, theta, fit.b)
    F_u, _, _ = focei_gradient(dm["unweighted"], focei, theta, b)
    l_pa, l_sc = PA_loglikelihood(theta, pa; nodes = NODES), SCSH_loglikelihood(theta, scsh; nodes = NODES)
    push!(split_rows, (fit = arm, start = fit.start, start_point_row = fit.row, objective_stored = fit.F,
                       starts_finished = fit.n_done, log_likelihood_sctl_weighted = -F_w,
                       log_likelihood_sctl_unweighted = -F_u, log_likelihood_pa = l_pa, log_likelihood_scsh = l_sc,
                       objective_weighted = F_w - l_pa - l_sc, objective_unweighted = F_u - l_pa - l_sc,
                       max_mode_change = maximum(maximum.(abs, b .- fit.b))))
    # chi2 against the likelihood SDs
    m_pa = x2_moments(theta, pa.ts; nodes = NODES)[1]
    V = x2_mean_variance(theta, scsh.ts; nodes = NODES)[2] .+ scsh.noise_sd^2
    r_meas, r_event = Float64[], Float64[]
    s = exp(theta[3])
    for (i, ev) in enumerate(eachrow(events))
        k1, k2, tau = exp.(theta[[1, 2, 4]] .+ b[i])
        rows = meas[meas.cell .== ev.cell, :]
        append!(r_meas, (rows.x2 .- s .* x2_closed_form.(k1, k2, rows.time)) ./ SD)
        t_end = max(1.2 * ev.T, maximum(rows.time))
        tc = event_time(k1, k2, s, tau)
        push!(r_event, (ev.T - min(tc, t_end)) / SD)    # no crossing before t_end: event at t_end (root value not counted)
    end
    for (d, r) in (("PA", (pa.y .- m_pa) ./ pa.sigma), ("SCSH", (scsh.C .- V) ./ scsh.sigma),
                   ("SCTL measurements", r_meas), ("SCTL events", r_event))
        push!(chi_rows, (fit = arm, data = d, n = length(r), chi2 = sum(abs2, r), chi2_per_n = sum(abs2, r) / length(r)))
    end
    # ---- (1) sandwich of the arm's own objective, (2) estimates
    t = @elapsed begin
        Hf = focei_hessian_columns(dm[arm], focei, theta, b)
        H = (Hf .+ Hf') ./ 2 .+ extra_hessian(extra, theta)
        M = sandwich_meat(dm[arm], focei, theta, b, pa, scsh; nodes = NODES)
        se = sandwich_se(H, M)
    end
    println("$arm sandwich ", round(t; digits = 1), " s, Hessian asymmetry ",
            maximum(abs.(Hf .- Hf')) / maximum(abs.(Hf)), ", min eig H ", minimum(eigvals(Symmetric(H))))
    for j in 1:7
        push!(est_rows, (fit = arm, parameter = NAMES[j], log_value = theta[j], value = exp(theta[j]), truth = log_xi_true[j]))
        push!(unc_rows, (fit = arm, parameter = NAMES[j], estimate = theta[j], standard_error = se[j], width = 2 * 1.96 * se[j],
                         lower = theta[j] - 1.96 * se[j], upper = theta[j] + 1.96 * se[j]))
    end
    CSV.write(joinpath(OUT, "hessian_and_meat_$arm.csv"), DataFrame([(block = n, i = i, j = j, value = A[i, j])
                                                                     for (n, A) in (("hessian", H), ("meat", M)) for i in 1:7 for j in 1:7]))
end
CSV.write(joinpath(OUT, "estimates.csv"), DataFrame(est_rows))
CSV.write(joinpath(OUT, "sandwich.csv"), DataFrame(unc_rows))
CSV.write(joinpath(OUT, "log_likelihood_split.csv"), DataFrame(split_rows))
CSV.write(joinpath(OUT, "chi_squared.csv"), DataFrame(chi_rows))
u = DataFrame(unc_rows)
println(unstack(u, :parameter, :fit, :width))
println(DataFrame(split_rows))
println(unstack(DataFrame(chi_rows), :data, :fit, :chi2_per_n))
