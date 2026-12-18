# Single-cell time-lapse (SCTL) part of the conversion reaction model as a NoLimits model.
# Fixed effects k1, k2, s, tau and the variances D_1, D_2, D_3 of the random effects on k1, k2 and tau, on the natural
# scale and declared with scale = :log, so the optimizer works in log_xi = (log k1, log k2, log s, log tau, log D_1,
# log D_2, log D_3). Random effects carry their location: log_x_i ~ N(log x, D).
# States x1, x2 with x1 -> x2 at rate k1 and x2 -> x1 at rate k2, x1(0) = k1 / (k1 + k2), x2(0) = k2 / (k1 + k2).
# Observable s x2, error standard deviation sd (covariate column sd of the data, 0.06). Event g = s x2 - x1(0) tau = 0,
# i.e. x2 crosses thr = x1(0) tau / s. The root value of a cell without crossing is g(t_end) = s (x2(t_end) - thr), hence s * rv.
# Event time and root value have standard deviation sd.
# The event fires only on upward crossings, NoLimits detects both directions. x2 is
# monotone, so g crosses zero upwards iff g(0) < 0 and g crosses at all. For a cell with g(0) > 0 the threshold of
# the crossing nodes is lifted by off = 2 - thr to 2, above the range of x2 (x2 < 1), so no crossing is detected and
# tc = t_end. The root value rv = x2(t_end) - 2 is shifted back by off, which gives s (x2(t_end) - thr).
# For g(0) < 0 the offset is 0, values and gradients are those of the plain threshold.
# The model is built at run time by a function, as apoptosis_model().
conversion_model() = @Model begin
    @fixedEffects begin
        k1 = RealNumber(1.0; scale = :log); k2 = RealNumber(1.0; scale = :log); s = RealNumber(1.0; scale = :log)
        tau = RealNumber(1.0; scale = :log); D_1 = RealNumber(1.0; scale = :log); D_2 = RealNumber(1.0; scale = :log)
        D_3 = RealNumber(1.0; scale = :log)
    end
    @covariates begin
        t = Covariate()
        sd = ConstantCovariate(; constant_on = :ID)   # noise standard deviation of y, z and rz (column sd, 0.06)
    end
    @randomEffects begin
        log_k1_i  = RandomEffect(Normal(log(k1), sqrt(D_1)); column = :ID)
        log_k2_i  = RandomEffect(Normal(log(k2), sqrt(D_2)); column = :ID)
        log_tau_i = RandomEffect(Normal(log(tau), sqrt(D_3)); column = :ID)
    end
    @preDifferentialEquation begin
        k1_i = exp(log_k1_i); k2_i = exp(log_k2_i); tau_i = exp(log_tau_i)
        thr = k1_i / (k1_i + k2_i) * tau_i / s     # event threshold on x2
        off = k2_i / (k1_i + k2_i) > thr ? 2 - thr : zero(thr)   # g(0) > 0: no upward crossing (see above)
        thr_up = thr + off                   # threshold of the crossing nodes
    end
    @DifferentialEquation begin
        D(x1) ~ -(k1_i * x1 - k2_i * x2)
        D(x2) ~ k1_i * x1 - k2_i * x2
    end
    @initialDE begin
        x1 = k1_i / (k1_i + k2_i); x2 = k2_i / (k1_i + k2_i)
    end
    @formulas begin
        tc = crossing_time(:x2, :thr_up)     # event time, t_end of the cell if no crossing
        rv = crossing_rootval(:x2, :thr_up)  # 0 if crossed, else x2(t_end) - thr_up
        y  ~ Normal(s * x2(t), sd)
        z  ~ Normal(tc, sd)
        rz ~ Normal(s * (rv + off), sd)
    end
end

# x2 at the times ts for the rates lin_k1, lin_k2 (no event), by the ODE solver with absolute tolerance 1e-16 and
# relative tolerance 1e-8. nothing if the solve fails.
x2_rhs(u, lin_p, t) = (v = lin_p[1] * u[1] - lin_p[2] * u[2]; SVector(-v, v))
function solve_x2(lin_k1, lin_k2, ts)
    u0 = SVector(lin_k1, lin_k2) ./ (lin_k1 + lin_k2)
    sol = solve(ODEProblem(x2_rhs, u0, (0.0, ts[end]), SVector(lin_k1, lin_k2)), Tsit5(); saveat = ts,
                abstol = 1e-16, reltol = 1e-8, verbose = OrdinaryDiffEq.SciMLLogging.None())
    (SciMLBase.successful_retcode(sol) && length(sol.u) == length(ts)) || return nothing
    [u[2] for u in sol.u]
end

# Closed form of x2 (data generator, simulate.jl): x2 moves from k2 / (k1 + k2) to k1 / (k1 + k2) with rate k1 + k2.
x2_closed_form(lin_k1, lin_k2, t) = (lin_k1 + (lin_k2 - lin_k1) * exp(-(lin_k1 + lin_k2) * t)) / (lin_k1 + lin_k2)
