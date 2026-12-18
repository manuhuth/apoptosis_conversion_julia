# Forward sensitivity equations for the Figure S1 comparison, shared by both models (included).
#
# A cell has the parameter vector x (log scale, the argument of the model's map x -> lin_p). The ODE
# du/dt = f(u, lin_p) depends on the entries ode_idx of x. The augmented system integrates, as plain Float64
# states with the error control of the solver on every component,
#   u                      (n states)
#   S_k   = du/dx_k        for k in ode_idx                 (first-order sensitivities)
#   S2_ak = d2u/dx_a dx_k  for a in re_ode_idx, k in ode_idx (second-order, random effect a, any k)
# with dS_k/dt = f_u S_k + f_{x_k} and dS2_ak/dt = f_u S2_ak + f_uu[S_a, S_k] + f_ux_a S_k + f_ux_k S_a + f_{x_a x_k}.
# The right-hand side of the augmented system is f evaluated on nested dual numbers that carry (u, S, S2), which
# gives exactly these terms (the derivatives of the vector field f by automatic differentiation of f, as
# SciMLSensitivity does, instead of AMICI's symbolic derivatives). The solver never sees a dual number.
#
# At the save times and at the event the solution is returned as nested duals over x: outer partials for the
# random effects (re_idx), inner partials for all entries of x. Observation functions, priors and the Laplace
# formula are then evaluated on these numbers, which applies the chain rule to the algebraic parts.
using ForwardDiff: Dual, value, partials, Partials
using OrdinaryDiffEq, SciMLBase, StaticArrays, LinearAlgebra

struct TagSensInner end
struct TagSensOuter end
struct TagObsInner end
struct TagObsOuter end

# Model description. ode_idx: entries of x that enter f or u0. re_idx: random effects (positions in x).
# lin(x): x -> lin_p (generic). u0(lin_p, cov). f!(du, u, lin_p). event_g(u, lin_p): event function, crosses zero
# upwards. event_gdot(u, du, lin_p): its time derivative given du = f(u).
struct SensSpec{F, U, L, G, GD}
    n::Int
    nx::Int
    ode_idx::Vector{Int}
    re_idx::Vector{Int}
    f!::F
    u0::U
    lin::L
    event_g::G
    event_gdot::GD
end
re_ode_idx(s::SensSpec) = [k for k in s.re_idx if k in s.ode_idx]

# ---- augmented right-hand side -------------------------------------------------------------------------
struct AugRHS{SP, DD, P}
    spec::SP
    n1::Int
    n2::Int
    pos1::Vector{Int}       # pos1[k] = position of x_k in ode_idx, 0 if x_k does not enter the ODE
    out1::Vector{Int}       # out1[a] = position in ode_idx of the a-th random effect of re_ode_idx
    lin::P                  # lin_p as nested duals (constant in time)
    ud::Vector{DD}
    dud::Vector{DD}
    cov::Any
end

function seed_x(::Val{N1}, ::Val{N2}, x, pos1, a_of) where {N1, N2}
    # a_of[k] = outer index of x_k (0 if not a second-order direction)
    TI, TO = typeof(ForwardDiff.Tag(TagSensInner(), Float64)), typeof(ForwardDiff.Tag(TagSensOuter(), Float64))
    DI = Dual{TI, Float64, N1}
    [Dual{TO}(DI(x[k], Partials(ntuple(j -> Float64(pos1[k] == j), Val(N1)))),
              Partials{N2, DI}(ntuple(a -> DI(Float64(a_of[k] == a), Partials(ntuple(_ -> 0.0, Val(N1)))), Val(N2))))
     for k in eachindex(x)]
end

function AugRHS(spec::SensSpec, x, cov; second_order = true)
    n1 = length(spec.ode_idx)
    r2 = second_order ? re_ode_idx(spec) : Int[]
    n2 = length(r2)
    pos1 = [something(findfirst(==(k), spec.ode_idx), 0) for k in 1:spec.nx]
    a_of = [something(findfirst(==(k), r2), 0) for k in 1:spec.nx]
    xd = seed_x(Val(n1), Val(n2), x, pos1, a_of)
    lin = spec.lin(xd)
    DD = eltype(xd)
    AugRHS(spec, n1, n2, pos1, [pos1[k] for k in r2], lin, Vector{DD}(undef, spec.n), Vector{DD}(undef, spec.n), cov)
end
aug_length(A::AugRHS) = A.spec.n * (1 + A.n1 + A.n2 * A.n1)

@inline s1_index(n, i, k) = n + (k - 1) * n + i
@inline s2_index(n, n1, i, a, k) = n + n * n1 + ((a - 1) * n1 + (k - 1)) * n + i

function unpack!(ud::Vector{Dual{TO, Dual{TI, Float64, N1}, N2}}, U, A) where {TO, TI, N1, N2}
    n = A.spec.n
    DI = Dual{TI, Float64, N1}
    @inbounds for i in 1:n
        inner = DI(U[i], Partials(ntuple(k -> U[s1_index(n, i, k)], Val(N1))))
        outer = ntuple(a -> DI(U[s1_index(n, i, A.out1[a])], Partials(ntuple(k -> U[s2_index(n, N1, i, a, k)], Val(N1)))),
                       Val(N2))
        ud[i] = Dual{TO}(inner, Partials{N2, DI}(outer))
    end
    ud
end
function pack!(dU, dud, A)
    n, n1, n2 = A.spec.n, A.n1, A.n2
    @inbounds for i in 1:n
        d = dud[i]
        dU[i] = value(value(d))
        for k in 1:n1
            dU[s1_index(n, i, k)] = partials(value(d))[k]
        end
        for a in 1:n2, k in 1:n1
            dU[s2_index(n, n1, i, a, k)] = partials(partials(d)[a])[k]
        end
    end
    dU
end
function (A::AugRHS)(dU, U, p, t)
    unpack!(A.ud, U, A)
    A.spec.f!(A.dud, A.ud, A.lin)
    pack!(dU, A.dud, A)
    nothing
end
aug_u0(A::AugRHS) = pack!(zeros(aug_length(A)), A.spec.u0(A.lin, A.cov), A)

# ---- solve -----------------------------------------------------------------------------------------------
# Solve the augmented system on [0, t_end], save at tsave, record the first upward zero of event_g.
# Returns the augmented states at tsave, and (hit, t_c, U(t_c)).
# Production solver logic of the cell solves: alg with at most 1e4 steps, else the stiff fallback
# AutoVern7(Rodas5P()) (Jacobian of the augmented system by finite differences).
function solve_aug(A::AugRHS, tsave, t_end; alg = Tsit5(), kwargs = (; abstol = 1e-8, reltol = 1e-12, maxiters = 10^4))
    spec = A.spec
    linv = map(l -> value(value(l)), A.lin)
    hit, tc, Uc = Ref(false), Ref(t_end), Ref(Float64[])
    function record!(integrator)
        if !hit[]
            hit[], tc[], Uc[] = true, integrator.t, copy(integrator.u)
        end
        nothing
    end
    cb = ContinuousCallback((U, t, integrator) -> spec.event_g(view(U, 1:spec.n), linv), record!, nothing;
                            save_positions = (false, false))
    prob = ODEProblem{true, SciMLBase.FullSpecialize}(A, aug_u0(A), (0.0, t_end))
    quiet = (; verbose = OrdinaryDiffEq.SciMLLogging.None())
    sol = solve(prob, alg; saveat = tsave, callback = cb, kwargs..., quiet...)
    if !SciMLBase.successful_retcode(sol)
        hit[] = false
        sol = solve(prob, AutoVern7(Rodas5P(autodiff = AutoFiniteDiff())); saveat = tsave, callback = cb, kwargs...,
                    maxiters = 10^6, quiet...)
    end
    SciMLBase.successful_retcode(sol) || error("augmented solve failed: $(sol.retcode)")
    sol.u, hit[], tc[], Uc[]
end

# ---- lift to observation duals over all of x --------------------------------------------------------------
# DF: outer partials for the random effects re_idx (n_re), inner partials for x (nx).
function lift(U, A::AugRHS, ::Val{NX}, ::Val{NR}) where {NX, NR}
    spec, n, n1 = A.spec, A.spec.n, A.n1
    TI, TO = typeof(ForwardDiff.Tag(TagObsInner(), Float64)), typeof(ForwardDiff.Tag(TagObsOuter(), Float64))
    DI = Dual{TI, Float64, NX}
    r2 = A.n2 == 0 ? Int[] : re_ode_idx(spec)
    map(1:n) do i
        s1(k) = A.pos1[k] == 0 ? 0.0 : U[s1_index(n, i, A.pos1[k])]
        inner = DI(U[i], Partials(ntuple(s1, Val(NX))))
        outer = ntuple(Val(NR)) do a
            k_a = spec.re_idx[a]
            a2 = something(findfirst(==(k_a), r2), 0)
            a2 == 0 && return DI(s1(k_a), Partials(ntuple(_ -> 0.0, Val(NX))))
            DI(s1(k_a), Partials(ntuple(k -> A.pos1[k] == 0 ? 0.0 : U[s2_index(n, n1, i, a2, A.pos1[k])], Val(NX))))
        end
        Dual{TO}(inner, Partials(outer))
    end
end
function seed_obs(x, re_idx, ::Val{NX}, ::Val{NR}) where {NX, NR}
    TI, TO = typeof(ForwardDiff.Tag(TagObsInner(), Float64)), typeof(ForwardDiff.Tag(TagObsOuter(), Float64))
    DI = Dual{TI, Float64, NX}
    [Dual{TO}(DI(x[k], Partials(ntuple(j -> Float64(j == k), Val(NX)))),
              Partials(ntuple(a -> DI(Float64(re_idx[a] == k), Partials(ntuple(_ -> 0.0, Val(NX)))), Val(NR))))
     for k in eachindex(x)]
end

# Solve one cell: states at tsave and the event quantities as observation duals.
# Event time t_c: g(t_c, x) = 0 with g = event_g(u(t, x), lin_p(x)). Taylor step from the recorded root s,
# delta = -g0/g1 - g2 g0^2 / (2 g1^3), g0 = g(s), g1 = dg/dt(s), g2 = d2g/dt2(s) (Float64), evaluated on the
# duals. This gives the implicit-function derivatives dt_c/dx and d2t_c/dx_a dx_k exactly.
# Returns (states at tsave, t_c, root value r, hit): r = 0 if the event occurs, else g(t_end); t_c = t_end
# without event.
# second_order = false: first-order sensitivities only, the second derivatives of the result are then zero.
function cell_solution(spec::SensSpec, x, cov, tsave, t_end, ::Val{NX}, ::Val{NR}; second_order = true, ode...) where {NX, NR}
    A = AugRHS(spec, x, cov; second_order)
    Us, hit, s, Uc = solve_aug(A, tsave, t_end; ode...)
    xd = seed_obs(x, spec.re_idx, Val(NX), Val(NR))
    lin = spec.lin(xd)
    states = [lift(U, A, Val(NX), Val(NR)) for U in Us]
    if hit
        uc = lift(Uc, A, Val(NX), Val(NR))
        du = similar(uc)
        spec.f!(du, uc, lin)
        g0 = spec.event_g(uc, lin)
        g1 = spec.event_gdot(uc, du, lin)
        # second time derivative of g along the trajectory (values only)
        uv = map(v -> value(value(v)), uc)
        linv = map(v -> value(value(v)), lin)
        fv(u) = (d = similar(u); spec.f!(d, u, linv); d)
        g2 = ForwardDiff.derivative(tau -> (u = uv .+ tau .* fv(uv); spec.event_gdot(u, fv(u), linv)), 0.0)
        tc = s - g0 / g1 - g2 * g0^2 / (2 * g1^3)
        r = zero(g0)
    else
        tc = zero(lin[1]) + t_end
        r = spec.event_g(states[end], lin)
    end
    states, tc, r, hit
end

# First-order solve only (population-average data): states at tsave as duals with partials over x.
function cell_solution1(spec::SensSpec, x, cov, tsave; ode...)
    A = AugRHS(spec, x, cov; second_order = false)
    Us, _, _, _ = solve_aug(A, tsave, tsave[end]; ode...)
    nx = spec.nx
    [[(k -> (A.pos1[k] == 0 ? 0.0 : U[s1_index(spec.n, i, A.pos1[k])])).(1:nx) for i in 1:spec.n] for U in Us],
    [U[1:spec.n] for U in Us]
end

# ---- Laplace (FOCEI) contribution of one cell and its total derivative ----------------------------------------
# mu: observation duals (DF), y, sigma: data and noise SD. Cell parameters v = (eta (n_re), theta (n_theta));
# xv[k] = position in v of x_k (eta_a for x_{re_idx[a]}, a theta entry otherwise, 0 if constant).
# prior(v): log density of eta given theta (generic). precision(theta): diagonal of the prior precision.
# Returns F = w [-(log p(y|eta) + log p(eta)) - n_re/2 log 2pi + 1/2 log det H], H = J' R^-1 J + Omega^-1,
# its total gradient in theta (implicit function theorem for d eta_hat / d theta with the exact Hessian of the
# log joint density), and the gradient and exact Hessian of the log joint density in eta (inner Newton step).
function focei_cell(mu, y, sigma, xv, n_re, n_theta, prior, precision, v, w)
    nv = n_re + n_theta
    L = -0.5 * sum(((y[o] - mu[o]) / sigma[o])^2 for o in eachindex(mu)) - sum(log, sigma) - length(mu) * 0.5 * log(2pi)
    nx = length(xv)
    gv = zeros(nv)                       # d log f / d v
    Gv = zeros(n_re, nv)                 # d2 log f / d eta d v
    for k in 1:nx
        xv[k] == 0 && continue
        gv[xv[k]] += partials(value(L))[k]
        for a in 1:n_re
            Gv[a, xv[k]] += partials(partials(L)[a])[k]
        end
    end
    gp = ForwardDiff.gradient(prior, v)
    Hp = ForwardDiff.hessian(prior, v)
    gv .+= gp
    Gv .+= Hp[1:n_re, :]
    # FOCEI curvature and its derivatives
    J = [value(partials(mu[o])[a]) for o in eachindex(mu), a in 1:n_re]
    Rinv = Diagonal(1 ./ sigma .^ 2)
    theta = v[n_re+1:end]
    H = Symmetric(J' * Rinv * J + Diagonal(precision(theta)))
    C = cholesky(H)
    Hinv = inv(C)
    dprec = ForwardDiff.jacobian(precision, theta)        # n_re x n_theta
    ld = zeros(nv)                                        # d (1/2 log det H) / d v
    for k in 1:nx
        xv[k] == 0 && continue
        dJ = [partials(partials(mu[o])[a])[k] for o in eachindex(mu), a in 1:n_re]
        dH = dJ' * Rinv * J
        ld[xv[k]] += sum(Hinv .* (dH + dH')) / 2
    end
    for j in 1:n_theta
        ld[n_re+j] += sum(diag(Hinv) .* dprec[:, j]) / 2
    end
    Hex = Gv[:, 1:n_re]
    deta = -(Symmetric(Hex) \ Gv[:, n_re+1:end])
    grad = w .* (-gv[n_re+1:end] .+ ld[n_re+1:end] .+ deta' * ld[1:n_re])
    F = w * (-(value(value(L)) + prior(v)) - n_re / 2 * log(2pi) + logdet(C) / 2)
    (; F, grad, g_eta = gv[1:n_re], H_eta = Symmetric(Hex), H_gn = -H, logf = value(value(L)) + prior(v))
end
