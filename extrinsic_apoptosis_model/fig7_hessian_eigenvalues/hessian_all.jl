# Figure 7 all-data row: Hessian of the all-data objective at the estimate of one start. It is the Hessian computation of
# Table S7 (../tableS7_parameter_estimates, start 334 = rank 1) for another start, with the reference objective as the
# 4th argument; the unsymmetrised first-order conditional estimation with interaction (FOCEI) block is written to
# hessian_focei.csv and the eigenvalues of the Hessian to eigenvalues.csv. Objective, step h = 1e-2 and inner solve as in
# Table S7. No fit.
#   julia -t 8 --project=../../MixedEffectDataIntegration hessian_all.jl <estimate file> <modes file> <outdir> <objective_reference> [check]
# estimate file  35 lines log_xi, entry 22 = logit(alpha / lin_alpha_max)
#                (data/multistart_fit_all/parameter_estimate_<k>.txt, start 334: ../fits/results/all/parameter_estimate.txt)
# modes file     modes b_i = eta_i - beta at the estimate (one line per cell, 8 entries), refined once by the exact inner solve
# objective_reference  final objective of the start (data/hessian_starts.csv)
# check          only the objective check (no Hessian)
# Writes objective_check.csv, hessian_focei.csv, eigenvalues.csv into <outdir>.
# Objective: SCTL by FOCEI (weighted, weights 1/N_s), PA Gauss-Hermite 6 nodes (pa.csv), SCSH (scsh.csv),
# the real data of the module (data/ExtrinsicApoptosis).
using MixedEffectDataIntegration
using MixedEffectDataIntegration.ExtrinsicApoptosis
using MixedEffectDataIntegration.ExtrinsicApoptosis: load_pa, load_scsh, PA_loglikelihood, SCSH_loglikelihood
using LinearAlgebra: Symmetric, eigvals
using NoLimits: set_solver_config, FOCEI, NewtonInner, ExactHessianCurvature
using OrdinaryDiffEq: Tsit5, AutoVern7, Rodas5P

const xi_file, b_file, outdir = ARGS[1], ARGS[2], ARGS[3]
const F_REF = parse(Float64, ARGS[4])    # final objective of the multistart fit of the start
const CHECK_ONLY = length(ARGS) > 4 && ARGS[5] == "check"
mkpath(outdir)

model = set_solver_config(apoptosis_model(); alg = Tsit5(), fallback_alg = AutoVern7(Rodas5P()), stiffness_check = 2e4,
                          saveat_mode = :saveat, kwargs = (; abstol = 1e-8, reltol = 1e-12, maxiters = 10^4),
                          fallback_kwargs = (; maxiters = 10^5))
const focei_exact = FOCEI(; inner_grad_tol = 1e-10, multistart_n = 0, multistart_k = 0,
                          inner_optimizer = NewtonInner(; curvature = ExactHessianCurvature(), g_abstol = 1e-10,
                                                        x_abstol = 0.0, maxiters = 100, globalization = :trust_region))
const pa, scsh = load_pa(), load_scsh()
const datamodel = data_model(model; weighted = true)

xi_hat = parse.(Float64, filter(!isempty, readlines(xi_file)))
length(xi_hat) == 35 || error("$xi_file: 35 entries expected")
b_hat = [parse.(Float64, split(line, ",")) for line in filter(!isempty, readlines(b_file))]

# objective check at xi_hat: modes refined from b_hat by the exact inner solve
t_F = @elapsed F_sctl, _, b_hat = focei_gradient(datamodel, focei_exact, xi_hat, b_hat)
l_pa, l_sc = PA_loglikelihood(xi_hat, pa), SCSH_loglikelihood(xi_hat, scsh)    # defaults: Gauss-Hermite, 6 nodes
F = F_sctl - l_pa - l_sc
println("objective check: SCTL ", F_sctl, " PA ", l_pa, " SCSH ", l_sc, " objective ", F, " reference ", F_REF, " difference ",
        F - F_REF, "  (", round(t_F; digits = 1), " s)"); flush(stdout)
write(joinpath(outdir, "objective_check.csv"),
      "objective,objective_reference,difference,sctl_weighted,pa,scsh\n$F,$F_REF,$(F - F_REF),$F_sctl,$l_pa,$l_sc\n")
abs(F - F_REF) <= 1e-3 || error("objective at the estimate is $F, reference $F_REF, |difference| > 1e-3")
CHECK_ONLY && exit(0)

H = focei_hessian_columns(datamodel, focei_exact, xi_hat, b_hat, 1:35)
open(io -> foreach(i -> println(io, join(H[i, :], ",")), 1:35), joinpath(outdir, "hessian_focei.csv"), "w")    # unsymmetrised
println("max |H_FOCEI - H_FOCEI'| ", maximum(abs.(H .- H')))
H = (H .+ H') ./ 2 .+ extra_hessian(xi_hat, pa, scsh)
write(joinpath(outdir, "eigenvalues.csv"), join(eigvals(Symmetric(H)), "\n") * "\n")
println("eigenvalues ", extrema(eigvals(Symmetric(H))))
