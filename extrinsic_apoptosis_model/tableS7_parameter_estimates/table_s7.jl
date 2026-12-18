# Table S7: sandwich standard errors and 95 % Wald intervals of the all-data weighted estimate of the extrinsic apoptosis model
# (start 334 of the 600 start points, objective -52.7762711085 in fits/results/all/starts.csv). Sandwich covariance H^-1 M H^-1 with the Hessian
# H and the meat M of the weighted objective (first-order conditional estimation with interaction, FOCEI, for the single-cell
# time-lapse data (SCTL); population-average (PA) and single-cell snapshot (SCSH) data) (functions focei_hessian_columns, extra_hessian, sandwich_meat and
# sandwich_se of the package). No fit.
#
# Reads    ../fits/results/all/parameter_estimate.txt  35 lines log_xi, entry 22 = logit(alpha / lin_alpha_max)
#          ../fits/results/all/random_effect_modes.csv   modes b_i = eta_i - beta at xi (one line per cell, 8 entries)
#          ../../MixedEffectDataIntegration/data/ExtrinsicApoptosis (the real data)
# Writes   results/objective_check.csv   objective at the estimate (SCTL weighted, PA, SCSH) and its difference to the reference value
#          results/intervals.csv parameter, parameter_estimate, standard_error, lower, upper and the same on the natural scale (the table)
#          results/hessian.csv, results/sandwich_meat.csv  Hessian and meat, 35 x 35, no header, order of intervals.csv
# Run      (from this folder; 8 threads, about 6 GiB memory)
#   julia -t 8 --project=../../MixedEffectDataIntegration table_s7.jl          sandwich and objective check
#   julia -t 8 --project=../../MixedEffectDataIntegration table_s7.jl check    only the objective check
# Optional arguments for another estimate: xi_file b_file outdir [check]
# Reproducibility: a full rerun (8 threads) reproduces xi_hat exactly and the objective to 1.6e-7, the Hessian H to a relative
# 4e-7 of its largest entry and the standard errors to within 0.8 % (median 0.002 %); 34 of the 245 numbers of intervals.csv
# differ in the third decimal from the shipped results/ (the values of the table). The differences stem from the numerical
# solves (threaded summation order, tolerance of the inner mode solves); the shipped files are the ones of the manuscript.
# Objective: SCTL by FOCEI (weighted, weights 1/N_s), PA Gauss-Hermite 6 nodes (pa.csv), SCSH (scsh.csv).
using MixedEffectDataIntegration
using MixedEffectDataIntegration.ExtrinsicApoptosis
using MixedEffectDataIntegration.ExtrinsicApoptosis: load_pa, load_scsh, lin_alpha_max, logistic, PA_loglikelihood,
                                                    SCSH_loglikelihood
using LinearAlgebra: Symmetric, isposdef, eigvals
using NoLimits: set_solver_config, FOCEI, NewtonInner, ExactHessianCurvature
using OrdinaryDiffEq: Tsit5, AutoVern7, Rodas5P
using CSV, DataFrames

const F_REF = -52.776271209043756    # reference objective at the all-data estimate (stop if |diff| > 1e-3)
const F_START = -52.7762711085    # final objective of start 334 in fits/results/all/starts.csv (printed for comparison)
const CHECK_ONLY = "check" in ARGS
const args = filter(!=("check"), ARGS)
const xi_file = length(args) >= 1 ? args[1] : joinpath(@__DIR__, "..", "fits", "results", "all", "parameter_estimate.txt")
const b_file = length(args) >= 2 ? args[2] : joinpath(@__DIR__, "..", "fits", "results", "all", "random_effect_modes.csv")
const outdir = length(args) >= 3 ? args[3] : joinpath(@__DIR__, "results")
mkpath(outdir)

const NAMES = [["log_KDR", "log_KDL", "log_kF", "log_koF", "log_k55", "log_kcis", "log_ktr55", "log_ktr43", "log_kin",
                "log_kbid", "log_kpr", "log_R0_CD95", "log_R0_wt", "log_FADD0", "log_p55_0", "log_BID0", "log_PrER0_CD95",
                "log_PrER0_wt", "log_PrNES0_CD95", "log_PrNES0_wt", "log_V", "logit_alpha", "log_sG", "log_sC"];
               ["log_D$k" for k in 1:11]]

model = set_solver_config(apoptosis_model(); alg = Tsit5(), fallback_alg = AutoVern7(Rodas5P()), stiffness_check = 2e4,
                          saveat_mode = :saveat, kwargs = (; abstol = 1e-8, reltol = 1e-12, maxiters = 10^4),
                          fallback_kwargs = (; maxiters = 10^5))
const focei_exact = FOCEI(; inner_grad_tol = 1e-10, multistart_n = 0, multistart_k = 0,
                          inner_optimizer = NewtonInner(; curvature = ExactHessianCurvature(), g_abstol = 1e-10,
                                                        x_abstol = 0.0, maxiters = 100, globalization = :trust_region))
const pa, scsh = load_pa(), load_scsh()
const datamodel = MixedEffectDataIntegration.data_model(model; weighted = true)

xi_hat = parse.(Float64, filter(!isempty, readlines(xi_file)))
length(xi_hat) == 35 || error("$xi_file: 35 entries expected")
b_hat = [parse.(Float64, split(line, ",")) for line in filter(!isempty, readlines(b_file))]

# objective check at the estimate: modes refined from b_hat by the exact inner solve
t_F = @elapsed F_sctl, _, b_hat = focei_gradient(datamodel, focei_exact, xi_hat, b_hat)
l_pa, l_sc = PA_loglikelihood(xi_hat, pa), SCSH_loglikelihood(xi_hat, scsh)    # defaults: Gauss-Hermite, 6 nodes
F = F_sctl - l_pa - l_sc
println("objective check: SCTL ", F_sctl, " PA ", l_pa, " SCSH ", l_sc, " F ", F, " reference ", F_REF, " diff ", F - F_REF,
        "  (", round(t_F; digits = 1), " s)"); flush(stdout)
println("difference to the objective of the start table, ", F_START, ": ", F - F_START)
write(joinpath(outdir, "objective_check.csv"), "objective,objective_reference,difference,sctl_weighted,pa,scsh\n$F,$F_REF,$(F - F_REF),$F_sctl,$l_pa,$l_sc\n")
abs(F - F_REF) <= 1e-3 || error("objective at the estimate is $F, reference $F_REF, |diff| > 1e-3")
CHECK_ONLY && exit(0)

# sandwich H^-1 M H^-1
t0 = time()
H = focei_hessian_columns(datamodel, focei_exact, xi_hat, b_hat, 1:35)
H = (H .+ H') ./ 2 .+ extra_hessian(xi_hat, pa, scsh)
t_H = time() - t0
M = sandwich_meat(datamodel, focei_exact, xi_hat, b_hat, pa, scsh)
se = sandwich_se(H, M)
t_total = time() - t0
open(io -> foreach(i -> println(io, join(H[i, :], ",")), 1:35), joinpath(outdir, "hessian.csv"), "w")
open(io -> foreach(i -> println(io, join(M[i, :], ",")), 1:35), joinpath(outdir, "sandwich_meat.csv"), "w")

# natural scale: exp, entry 22 alpha = lin_alpha_max * logistic (monotone, so the interval maps endpointwise)
lin(x, j) = j == 22 ? lin_alpha_max * logistic(x) : exp(x)
lo, hi = xi_hat .- 1.96 .* se, xi_hat .+ 1.96 .* se
CSV.write(joinpath(outdir, "intervals.csv"),
          DataFrame(parameter = NAMES, parameter_estimate = xi_hat, standard_error = se, lower = lo, upper = hi,
                    natural_scale_estimate = lin.(xi_hat, 1:35), natural_scale_lower = lin.(lo, 1:35),
                    natural_scale_upper = lin.(hi, 1:35)))
println("H posdef ", isposdef(Symmetric(H)), "  eigenvalues ", extrema(eigvals(Symmetric(H))))
println("timing: objective check ", round(t_F; digits = 1), " s, Hessian ", round(t_H; digits = 1), " s, total sandwich ",
        round(t_total; digits = 1), " s")
println("max RSS ", round(Sys.maxrss() / 2^30; digits = 2), " GiB")
