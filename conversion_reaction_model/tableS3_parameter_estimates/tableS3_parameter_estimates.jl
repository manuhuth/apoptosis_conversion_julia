# Table S3: sandwich standard errors and 95 % Wald intervals of the conversion reaction model at the optimum of the
# weighted fit to the data of all three types (best of 50 starts: start 46, row 45 of start_points_200.csv, objective
# -72.806214390). Uses the sandwich functions of the package (src/ConversionReaction/uncertainty.jl).
#   julia -t 8 --project=../../MixedEffectDataIntegration tableS3_parameter_estimates.jl
# No fit is run. Reads
#   ../weighting_unweighted_vs_weighted/results/weighted/parameter_estimate.txt  7 lines log_xi (log k1, log k2, log s,
#                                                                                log tau, log D1, log D2, log D3)
#   ../weighting_unweighted_vs_weighted/results/weighted/random_effect_modes.csv modes b_i = eta_i - beta at log_xi (one
#                                                                                line per cell, k1, k2, tau), refined
#                                                                                here by the exact inner solve
# and the three data sets of the package (data/ConversionReaction/simulated_seed20261019).
# Writes into results/: objective_check.csv (objective at the estimate, reference objective, difference, SCTL part,
# PA and SCSH part), random_effect_modes_refined.csv, hessian.csv, meat.csv and intervals.csv (parameter, estimate,
# standard_error, lower, upper, natural-scale estimate and limits, true value).
# Objective as in fits/fit_conversion_one_start.jl: SCTL by first-order conditional estimation with interaction
# (FOCEI), weighted 1/N, PA and SCSH Gauss-Hermite 12 nodes.
using MixedEffectDataIntegration.ConversionReaction
using MixedEffectDataIntegration.ConversionReaction: load_sctl, load_pa, load_scsh, data_dir
using NoLimits: set_solver_config, FOCEI, NewtonInner, ExactHessianCurvature
using OrdinaryDiffEq: Tsit5
using CSV, DataFrames

const F_REF = -72.80621439048923    # objective of the stored optimum (weighting_unweighted_vs_weighted/results/weighted/starts.csv, start 46 = row 45)
const NODES = 12
const NAMES = ["log_k1", "log_k2", "log_s", "log_tau", "log_D1", "log_D2", "log_D3"]
const xi_file = joinpath(@__DIR__, "..", "weighting_unweighted_vs_weighted", "results", "weighted", "parameter_estimate.txt")
const b_file = joinpath(@__DIR__, "..", "weighting_unweighted_vs_weighted", "results", "weighted", "random_effect_modes.csv")
const outdir = joinpath(@__DIR__, "results")
mkpath(outdir)

model = set_solver_config(conversion_model(); alg = Tsit5(), saveat_mode = :saveat,
                          kwargs = (; abstol = 1e-12, reltol = 1e-12))
const focei_exact = FOCEI(; inner_grad_tol = 1e-10, multistart_n = 0, multistart_k = 0,
                          inner_optimizer = NewtonInner(; curvature = ExactHessianCurvature(), g_abstol = 1e-10,
                                                        x_abstol = 0.0, maxiters = 100, globalization = :trust_region))
const dir = joinpath(data_dir, "simulated_seed20261019")
const pa, scsh = load_pa(joinpath(dir, "pa.csv")), load_scsh(joinpath(dir, "scsh.csv"))
const datamodel = data_model(model; weighted = true, sctl = load_sctl(dir))
const extra = pa_scsh_objective(pa, scsh; nodes = NODES)

xi_hat = parse.(Float64, filter(!isempty, readlines(xi_file)))
length(xi_hat) == 7 || error("$xi_file: 7 entries expected")
b_hat = [parse.(Float64, split(line, ",")) for line in filter(!isempty, readlines(b_file))]
# no estimate within 1e-3 of a bound (none is expected)
any((xi_hat .- theta_lb .< 1e-3) .| (theta_ub .- xi_hat .< 1e-3)) && error("estimate at a bound: $xi_hat")

# Objective check at xi_hat: modes refined from b_hat by the exact inner solve
F_sctl, _, b_hat = focei_gradient(datamodel, focei_exact, xi_hat, b_hat)
F_extra = extra(exp.(xi_hat))    # -(log-likelihood PA + log-likelihood SCSH)
F = F_sctl + F_extra
println("objective check: SCTL ", F_sctl, " -(PA + SCSH) ", F_extra, " objective ", F, " reference ", F_REF, " difference ", F - F_REF); flush(stdout)
write(joinpath(outdir, "objective_check.csv"), "objective,reference_objective,difference,objective_sctl_weighted,objective_pa_scsh\n$F,$F_REF,$(F - F_REF),$F_sctl,$F_extra\n")
abs(F - F_REF) <= 1e-3 || error("objective at xi_hat is $F, reference $F_REF, |difference| > 1e-3")
open(io -> foreach(b -> println(io, join(b, ",")), b_hat), joinpath(outdir, "random_effect_modes_refined.csv"), "w")

# sandwich H^-1 M H^-1 (FOCEI block step h = 1e-3, the default of focei_hessian_columns)
H = focei_hessian_columns(datamodel, focei_exact, xi_hat, b_hat)
H = (H .+ H') ./ 2 .+ extra_hessian(extra, xi_hat)
M = sandwich_meat(datamodel, focei_exact, xi_hat, b_hat, pa, scsh; nodes = NODES)
se = sandwich_se(H, M)
open(io -> foreach(i -> println(io, join(H[i, :], ",")), 1:7), joinpath(outdir, "hessian.csv"), "w")
open(io -> foreach(i -> println(io, join(M[i, :], ",")), 1:7), joinpath(outdir, "meat.csv"), "w")

lo, hi = xi_hat .- 1.96 .* se, xi_hat .+ 1.96 .* se
table = DataFrame(parameter = NAMES, estimate = xi_hat, standard_error = se, lower = lo, upper = hi,
                  natural_scale_estimate = exp.(xi_hat), natural_scale_lower = exp.(lo), natural_scale_upper = exp.(hi),
                  true_value = log_xi_true)
CSV.write(joinpath(outdir, "intervals.csv"), table)
println(table)
