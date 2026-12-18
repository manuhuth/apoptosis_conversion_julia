# Population-average (PA) and snapshot (SCSH) log-likelihoods (no random effects in the data, population means and
# variances), the extra objective of the NoLimits fit. PA means by sigma points, Gauss-Hermite quadrature or Monte
# Carlo draws. The rules, means and log-likelihood terms are the ones of the core
# (src/population_average.jl), this file gives the model parts.
# log_xi = (beta in R^24, delta in R^11), entry 22 = logit(alpha / lin_alpha_max).

const lin_alpha_max = 1 - 1e-6

# Positions in beta of the 21 ODE parameters lin_p of a cell line:
# 11 rates | CD95R0 FADD0 p55_0 BID0 PrER0 PrNES0 V alpha | s_G s_C
const idx_p_CD95 = SA[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 19, 21, 22, 23, 24]
const idx_p_wt   = SA[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 18, 20, 21, 22, 23, 24]
# Positions in b (R^11, order of beta[12:22]) of the 8 random effects of a cell line
const idx_b_CD95 = SA[1, 3, 4, 5, 6, 8, 10, 11]
const idx_b_wt   = SA[2, 3, 4, 5, 7, 9, 10, 11]

# States (eq:apoptosis-ode)
#    1 C*       2 FADD     3 DISC     4 p55      5 DISCp55
#    6 p30      7 p43      8 p18      9 p18i    10 BID
#   11 tBID    12 PrF_ER  13 Pr_ER   14 PrF_NES 15 Pr_NES
function ode_model!(du, u, lin_p, t)
    @inbounds begin
        lin_kF, lin_koF, lin_k55, lin_kcis, lin_ktr55, lin_ktr43, lin_kin, lin_kbid, lin_kpr =
            lin_p[3], lin_p[4], lin_p[5], lin_p[6], lin_p[7], lin_p[8], lin_p[9], lin_p[10], lin_p[11]
        C, FADD, DISC, p55, DISCp55, p30, p43, p18 = u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8]
        BID, PrF_ER, PrF_NES = u[10], u[12], u[14]
        rho = lin_ktr55 * (DISCp55 + p30) + lin_ktr43 * p43    # trans cleavage rate per substrate molecule
        v1  = lin_kF * C * FADD - lin_koF * DISC
        v2  = lin_k55 * DISC * p55
        v3  = lin_kcis * DISCp55
        v4  = rho * DISCp55
        v5  = lin_kcis * p43
        v6  = rho * p30
        v7  = lin_kin * p18
        v8  = lin_kbid * (p43 + p18) * BID
        v9  = lin_kpr * p18 * PrF_ER
        v10 = lin_kpr * (p43 + p18) * PrF_NES
        du[1], du[2], du[3], du[4], du[5] = 0.0, -v1, v1 - v2 + v5 + v6, -v2, v2 - v3 - v4
        du[6], du[7], du[8], du[9], du[10] = v3 - v6, v4 - v5, v5 + v6 - v7, v7, -v8
        du[11], du[12], du[13], du[14], du[15] = v8, -v9, v9, -v10, v10
    end
    nothing
end

# Analytic Jacobian d du / d u (stiff solver and stiffness test)
function ode_jac!(J, u, lin_p, t)
    @inbounds begin
        C, FADD, DISC, p55, DISCp55, p30 = u[1], u[2], u[3], u[4], u[5], u[6]
        p43, p18, BID, PrF_ER, PrF_NES = u[7], u[8], u[10], u[12], u[14]
        lin_kF, lin_koF, lin_k55, lin_kcis, lin_ktr55, lin_ktr43, lin_kin, lin_kbid, lin_kpr =
            lin_p[3], lin_p[4], lin_p[5], lin_p[6], lin_p[7], lin_p[8], lin_p[9], lin_p[10], lin_p[11]
        rho = lin_ktr55 * (DISCp55 + p30) + lin_ktr43 * p43
        fill!(J, zero(eltype(J)))
        J[2, 1], J[2, 2], J[2, 3] = -lin_kF * FADD, -lin_kF * C, lin_koF
        J[3, 1], J[3, 2], J[3, 3], J[3, 4] = lin_kF * FADD, lin_kF * C, -lin_koF - lin_k55 * p55, -lin_k55 * DISC
        J[3, 5], J[3, 6], J[3, 7] = lin_ktr55 * p30, rho + lin_ktr55 * p30, lin_kcis + lin_ktr43 * p30
        J[4, 3], J[4, 4] = -lin_k55 * p55, -lin_k55 * DISC
        J[5, 3], J[5, 4], J[5, 5] = lin_k55 * p55, lin_k55 * DISC, -(lin_kcis + rho) - lin_ktr55 * DISCp55
        J[5, 6], J[5, 7] = -lin_ktr55 * DISCp55, -lin_ktr43 * DISCp55
        J[6, 5], J[6, 6], J[6, 7] = lin_kcis - lin_ktr55 * p30, -rho - lin_ktr55 * p30, -lin_ktr43 * p30
        J[7, 5], J[7, 6], J[7, 7] = rho + lin_ktr55 * DISCp55, lin_ktr55 * DISCp55, lin_ktr43 * DISCp55 - lin_kcis
        J[8, 5], J[8, 6], J[8, 7], J[8, 8] = lin_ktr55 * p30, rho + lin_ktr55 * p30, lin_kcis + lin_ktr43 * p30, -lin_kin
        J[9, 8] = lin_kin
        a, r = lin_kbid * BID, lin_kbid * (p43 + p18)
        J[10, 7], J[10, 8], J[10, 10], J[11, 7], J[11, 8], J[11, 10] = -a, -a, -r, a, a, r
        J[12, 8], J[12, 12], J[13, 8], J[13, 12] = -lin_kpr * PrF_ER, -lin_kpr * p18, lin_kpr * PrF_ER, lin_kpr * p18
        n, m = lin_kpr * PrF_NES, lin_kpr * (p43 + p18)
        J[14, 7], J[14, 8], J[14, 14], J[15, 7], J[15, 8], J[15, 14] = -n, -n, -m, n, n, m
    end
    nothing
end

# Initial state: C* in equilibrium with the ligand (dose L in nM), FADD, p55, BID and the probes at their
# initial amounts, all other states 0.
function make_u0(lin_p, L)
    lin_KDR, lin_KDL, lin_R0 = lin_p[1], lin_p[2], lin_p[12]
    C0 = lin_KDL^2 * L * lin_R0^3 / ((L + lin_KDL) * (lin_KDL^2 * lin_R0^2 + lin_KDR * (L + lin_KDL)^2))
    z = zero(C0)
    [C0, lin_p[13], z, lin_p[14], z, z, z, z, z, lin_p[15], z, lin_p[16], z, lin_p[17], z]
end

# lin_p of one cell: x_k = beta[idx_p[k]] (+ b[k - 11] for the random effects k = 12..19), entry k is
# exp(x_k), except alpha (k = 19) = lin_alpha_max * logistic(x_19).
function make_lin_p(log_beta, log_b_i, idx_p)
    SVector(ntuple(Val(21)) do k
        x = log_beta[idx_p[k]] + (12 <= k <= 19 ? log_b_i[k - 11] : zero(eltype(log_b_i)))
        k == 19 ? lin_alpha_max / (1 + exp(-x)) : exp(x)
    end)
end

primal_value(x::ForwardDiff.Dual) = primal_value(ForwardDiff.value(x))
primal_value(x) = x

# Solver of the PA time courses: Tsit5 with at most 1e4 steps, AutoVern7(Rodas5P()) if that fails or the cell
# is stiff. Stiff = spectral radius of the Jacobian at u0 times t_end above 2e4, or, for dual numbers, a failed
# Float64 Tsit5 probe. Tolerances abstol 1e-16, reltol 1e-8. Solver warnings off (abstol 1e-16
# makes every stiff solve print the dt_epsilon warning), failures are caught by the retcode check of the caller.
const ode_kwargs_PA = (; abstol = 1e-16, reltol = 1e-8, verbose = OrdinaryDiffEq.SciMLLogging.None())
function solve_ode_PA(lin_p, L, ts)
    f = ODEFunction{true, SciMLBase.FullSpecialize}(ode_model!; jac = ode_jac!)
    prob = ODEProblem{true, SciMLBase.FullSpecialize}(f, make_u0(lin_p, L), (zero(ts[end]), ts[end]), lin_p)
    quiet = merge(ode_kwargs_PA, (; maxiters = 10^4))
    J = zeros(15, 15)
    ode_jac!(J, primal_value.(prob.u0), primal_value.(lin_p), 0.0)
    stiff = !all(isfinite, J) || maximum(abs, eigvals(J)) * ts[end] > 2e4
    if !stiff && eltype(prob.u0) <: ForwardDiff.Dual
        probe = remake(prob; u0 = primal_value.(prob.u0), p = primal_value.(lin_p))
        stiff = !SciMLBase.successful_retcode(solve(probe, Tsit5(); save_everystep = false, save_start = false, quiet...))
    end
    solve_with(alg, kwargs) = solve(prob, alg; saveat = ts, save_idxs = 4:11, kwargs...)
    sol = stiff ? solve_with(AutoVern7(Rodas5P()), ode_kwargs_PA) : solve_with(Tsit5(), quiet)
    !stiff && !SciMLBase.successful_retcode(sol) ? solve_with(AutoVern7(Rodas5P()), ode_kwargs_PA) : sol
end

# Random effects (positions in b, the order of idx_b) of the PA means.
# Sigma points and Monte Carlo integrate over the first 7 (alpha does not enter): 15 sigma points, or fixed draws.
# Gauss-Hermite integrates over CD95R0, FADD0, p55_0, the other entries 0. With diagonal D this is exact for the
# normalised means up to the quadrature error: V does not enter the ODE and its factor E[V] cancels, BID enters
# linearly and does not feed back, so the BID and tBID fractions do not depend on BID0, and the probes are not
# observed. At t = 0 V and BID0 enter as log-normal factors in closed form (PA_t0_means).
const idx_pa_sampled = SA[1, 2, 3, 4, 5, 6, 7]
const idx_pa_ode     = SA[1, 2, 3]

# Points b (8 random effects in the order of idx_b) and weights of the PA means (core quadrature_points).
function pa_points(log_D, idx_b, means, nodes, draws = nothing)
    sd = SVector(ntuple(k -> exp(0.5 * log_D[idx_b[k]]), Val(8)))
    quadrature_points(sd, means == :gauss_hermite ? idx_pa_ode : idx_pa_sampled, means; nodes, draws)
end

# Time course means (n_time x 6, columns of pa_tc_measurands) as fractions of the caspase-8 and BID totals at
# t = 0, nothing if a point fails. The points are solved in parallel and summed in their order.
function PA_tc_means(log_xi, experiment; means = :gauss_hermite, nodes = 6, draws = nothing)
    log_beta, log_D = view(log_xi, 1:24), view(log_xi, 25:35)
    Y = output_means(pa_points(log_D, idx_b_CD95, means, nodes, draws), eltype(log_xi)) do b
        lin_p = make_lin_p(log_beta, b, idx_p_CD95)
        sol = solve_ode_PA(lin_p, experiment.L, experiment.ts)
        (SciMLBase.successful_retcode(sol) && length(sol.u) == length(experiment.ts)) || return nothing
        # factor V, u: p55 DISCp55 p30 p43 p18 p18i BID tBID
        lin_p[18], [SA[u[1] + u[2], u[4], u[3], u[5] + u[6], u[7], u[8]] for u in sol.u]
    end
    Y === nothing && return nothing
    hcat(Y[:, 1:4] ./ sum(Y[1, 1:4]), Y[:, 5:6] ./ sum(Y[1, 5:6]))
end

# t = 0 means: the 6 amounts V X divided by the mean volume, then the mean volume. No ODE.
# :gauss_hermite uses the closed form (diagonal D, independent lognormals) E[V X] / E[V] = E[X] = exp(beta_X + D_X/2)
# and E[V] = exp(beta_V + D_V/2). :monte_carlo averages over the draws of the experiment.
function PA_t0_means(log_xi, experiment; means = :gauss_hermite, draws = nothing)
    log_beta, log_D = view(log_xi, 1:24), view(log_xi, 25:35)
    if means == :gauss_hermite
        return [lognormal_mean(log_beta[experiment.idx_p[11 + k]], log_D[experiment.idx_b[k]]) for k in 1:7]
    end
    Y = output_mean(pa_points(log_D, experiment.idx_b, means, 0, draws)) do b
        lin_p = make_lin_p(log_beta, b, experiment.idx_p)
        lin_p[18], SA[lin_p[12], lin_p[13], lin_p[14], lin_p[15], lin_p[16], lin_p[17], one(lin_p[18])]
    end
    vcat(Y[SOneTo(6)] ./ Y[7], Y[7])
end

# means = :sigma_points, :gauss_hermite (with `nodes` nodes per dimension) or :monte_carlo (with `draws`, one
# 7 x n matrix per experiment in the order 9, 10, 11, 12), see pa_points and the core PA_loglikelihood.
PA_loglikelihood(log_xi::AbstractVector, pa; means = :gauss_hermite, nodes = 6, draws = nothing) =
    PA_loglikelihood(PA_tc_means, PA_t0_means, log_xi, pa; means, nodes, draws)

# SCSH: the variance of log(V X) is D_X + D_V (affine in b, exact), each recorded variance N(C | D_X + D_V, se^2).
function SCSH_loglikelihood(log_xi::AbstractVector, scsh)
    log_D = view(log_xi, 25:35)
    SCSH_loglikelihood(variance -> (variance.C - exp(log_D[variance.k]) - exp(log_D[10])) / variance.se, scsh)
end
