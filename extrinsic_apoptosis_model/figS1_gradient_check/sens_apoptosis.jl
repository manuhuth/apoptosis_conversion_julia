# Forward-sensitivity value and gradient of the apoptosis objective (included after setup_apoptosis.jl).
# SCTL: FOCEI contribution per cell (focei_cell), the same quantity as the NoLimits FOCEI objective.
# PA time courses: first-order sensitivities at every quadrature point. PA t = 0 and SCSH: closed forms, no ODE.
include(joinpath(@__DIR__, "sensitivity.jl"))

# x of a cell (21 entries, order of lin_p): 11 rates, 8 random effects (CD95R0 FADD0 p55_0 BID0 PrER0 PrNES0 V on
# log scale, alpha on the logit scale of alpha / lin_alpha_max), s_G, s_C.
lin_apoptosis(x) = [k == 19 ? EA.lin_alpha_max / (1 + exp(-x[k])) : exp(x[k]) for k in 1:21]
const apoptosis_spec = SensSpec(15, 21, collect(1:17), collect(12:19), (du, u, lin) -> EA.ode_model!(du, u, lin, 0.0), (lin, L) -> EA.make_u0(lin, L),
                                lin_apoptosis, (u, lin) -> u[11] - lin[19] * lin[15], (u, du, lin) -> du[11])

# SCTL cells: observation rows of load_sctl
const sigma_obs = (yp18 = 1e-3, yp43 = 5e-3, yER = 3.0, yNES = 5.0, yV = 300.0, z = 5.0, rz = 5.0)
function sctl_cells()
    df = EA.load_sctl()
    map(unique(df.ID)) do id
        rows = df[df.ID .== id, :]
        obs = Tuple{Int, Symbol, Float64}[]          # (row, field, y)
        for (j, row) in enumerate(eachrow(rows)), f in keys(sigma_obs)
            ismissing(row[f]) || push!(obs, (j, f, Float64(row[f])))
        end
        (; ts = Vector{Float64}(rows.t), obs, L = rows.L[1], c = rows.c[1], w = rows.w[1])
    end
end

# eta (8) and theta (35, optimizer coordinates) -> x and the map xv (position of x_k in v = (eta, theta))
idx_p_cell(c) = c == 1 ? EA.idx_p_CD95 : EA.idx_p_wt
idx_b_cell(c) = c == 1 ? EA.idx_b_CD95 : EA.idx_b_wt
xv_cell(c) = [k <= 11 || k >= 20 ? 8 + idx_p_cell(c)[k] : k - 11 for k in 1:21]
x_cell(eta, theta, c) = [k <= 11 || k >= 20 ? theta[idx_p_cell(c)[k]] : eta[k-11] for k in 1:21]
function prior_location(theta, c)
    p = idx_p_cell(c)
    m = [theta[p[11+a]] for a in 1:7]
    a = exp(theta[22]) / EA.lin_alpha_max
    push!(m, log(a / (1 - a)))
end
prior_precision(theta, c) = [exp(-theta[24+b]) for b in idx_b_cell(c)]
function prior_logpdf(v, c)
    eta, theta = v[1:8], v[9:end]
    m, prec = prior_location(theta, c), prior_precision(theta, c)
    sum(@. -0.5 * (eta - m)^2 * prec + 0.5 * log(prec) - 0.5 * log(2pi))
end

function mu_cell(cell, states, tc, r, x, lin)
    map(cell.obs) do (j, f, _)
        u = states[j]
        f == :yp18 ? lin[11] * u[8] : f == :yp43 ? lin[11] * u[7] : f == :yER ? lin[20] * u[12] :
        f == :yNES ? lin[21] * u[14] : f == :yV ? lin[18] : f == :z ? tc : r
    end
end

# Log joint density log p(y | eta) + log p(eta) of one cell, Float64 solve only (multistart screening)
function value_cell(cell, eta, theta)
    x = x_cell(eta, theta, cell.c)
    lin = lin_apoptosis(x)
    tc, hit = Ref(cell.ts[end]), Ref(false)
    cb = ContinuousCallback((u, t, i) -> u[11] - lin[19] * lin[15], i -> (hit[] || (tc[] = i.t; hit[] = true)), nothing;
                            save_positions = (false, false))
    prob = ODEProblem((du, u, p, t) -> EA.ode_model!(du, u, lin, t), EA.make_u0(lin, cell.L), (0.0, cell.ts[end]))
    quiet = (; verbose = OrdinaryDiffEq.SciMLLogging.None())
    sol = solve(prob, Tsit5(); saveat = cell.ts, callback = cb, abstol = 1e-8, reltol = 1e-12, maxiters = 10^4, quiet...)
    if !SciMLBase.successful_retcode(sol)
        hit[] = false
        sol = solve(prob, AutoVern7(Rodas5P()); saveat = cell.ts, callback = cb, abstol = 1e-8, reltol = 1e-12,
                    maxiters = 10^6, quiet...)
    end
    SciMLBase.successful_retcode(sol) || return -Inf
    r = hit[] ? 0.0 : sol.u[end][11] - lin[19] * lin[15]
    mu = mu_cell(cell, sol.u, tc[], r, x, lin)
    -sum(((o[3] - m) / sigma_obs[o[2]])^2 / 2 + log(sigma_obs[o[2]]) + log(2pi) / 2 for (o, m) in zip(cell.obs, mu)) +
        prior_logpdf(vcat(eta, theta), cell.c)
end

# Value and gradient of one cell at (eta, theta)
function sens_cell(cell, eta, theta; ode = (;), second_order = true)
    x = x_cell(eta, theta, cell.c)
    states, tc, r, _ = cell_solution(apoptosis_spec, x, cell.L, cell.ts, cell.ts[end], Val(21), Val(8); second_order, ode...)
    xd = seed_obs(x, apoptosis_spec.re_idx, Val(21), Val(8))
    lin = apoptosis_spec.lin(xd)
    mu = mu_cell(cell, states, tc, r, x, lin)
    y = [o[3] for o in cell.obs]
    sigma = [sigma_obs[o[2]] for o in cell.obs]
    focei_cell(mu, y, sigma, xv_cell(cell.c), 8, 35, v -> prior_logpdf(v, cell.c), th -> prior_precision(th, cell.c),
               vcat(eta, theta), cell.w)
end

# Inner Newton steps with the exact Hessian until max |d log f / d eta| <= tol, then value and gradient.
# Stops after maxiter steps (noise floor of the ODE solution), the field g gives the final max |grad|.
function sens_cell_mode(cell, eta, theta; tol = 1e-10, maxiter = 8, ode = (;))
    eta = copy(eta)
    for it in 0:maxiter
        res = sens_cell(cell, eta, theta; ode)
        g = maximum(abs, res.g_eta)
        (g <= tol || it == maxiter) && return (; res..., eta, iterations = it, g)
        eta .-= res.H_eta \ res.g_eta
    end
end

# All cells of a set (threads over cells): sum of F and gradients, modes
function sens_sctl(cells, etas, theta; ode = (;))
    out = Vector{Any}(undef, length(cells))
    Threads.@threads :greedy for i in eachindex(cells)
        out[i] = sens_cell_mode(cells[i], etas[i], theta; ode)
    end
    sum(o.F for o in out), sum(o.grad for o in out), [o.eta for o in out], [o.iterations for o in out], maximum(o.g for o in out)
end

# ---- PA ---------------------------------------------------------------------------------------------------
# xi = from_optimizer_parameters(theta). Time-course means as in EA.PA_tc_means (same points and weights), the state derivatives by
# first-order sensitivities, then the chain rule over xi on dual numbers. PA t = 0 means as EA.PA_t0_means.
const TagXi = typeof(ForwardDiff.Tag(:xi, Float64))
function seed_xi(xi)
    n = length(xi)
    [Dual{TagXi}(xi[j], Partials(ntuple(k -> Float64(k == j), Val(35)))) for j in 1:n]
end
function sens_pa_tc_means(xi, experiment; means, nodes, ode)
    xid = seed_xi(xi)
    log_beta, log_D = view(xid, 1:24), view(xid, 25:35)
    points = EA.pa_points(log_D, EA.idx_b_CD95, means, nodes)
    contributions = Vector{Any}(undef, length(points))
    Threads.@threads :greedy for j in eachindex(points)
        b, w = points[j]
        # x of the point as duals over xi
        xd = [k <= 11 || k >= 20 ? log_beta[EA.idx_p_CD95[k]] : log_beta[EA.idx_p_CD95[k]] + b[k-11] for k in 1:21]
        xv = map(value, xd)
        S, U = cell_solution1(apoptosis_spec, xv, experiment.L, experiment.ts; ode...)
        lin = lin_apoptosis(xd)
        contributions[j] = map(eachindex(U)) do t
            # u(xi) = u + sum_k S_k dx_k/dxi
            u = [U[t][i] + sum(S[t][i][k] * (xd[k] - xv[k]) for k in 1:17) for i in 1:15]
            w * lin[18] .* [u[4] + u[5], u[7], u[6], u[8] + u[9], u[10], u[11]]
        end
    end
    Y = sum(contributions)
    Y = permutedims(reduce(hcat, Y))
    hcat(Y[:, 1:4] ./ sum(Y[1, 1:4]), Y[:, 5:6] ./ sum(Y[1, 5:6]))
end
# u + sum_k S_k (xd_k - value) : xd_k - value is a dual with zero value and partials dx_k/dxi, so the sum carries
# exactly the chain rule du/dxi = sum_k S_k dx_k/dxi.

function sens_pa(theta, pa; means, nodes = 6, ode = (; alg = Tsit5(), kwargs = (; abstol = 1e-16, reltol = 1e-8, maxiters = 10^6)))
    xi = EA.from_optimizer_parameters(collect(theta))
    tc = [EA.normal_loglik(sens_pa_tc_means(xi, e; means, nodes, ode), e.y, e.sigma) for e in pa.tc]
    t0 = [EA.normal_loglik(EA.PA_t0_means(seed_xi(xi), e; means), e.y, e.sigma) for e in pa.t0]
    # gradient in theta: d xi / d theta is the identity except entry 22, on which PA does not depend
    to_theta(d) = (g = collect(partials(d)); @assert g[22] == 0; -g)
    (; F = -value.(vcat(tc, t0)), grad = to_theta.(vcat(tc, t0)))
end

# SCSH: closed form, analytic gradient of -log N(C | D_X + D_V, se^2) per experiment (13 CD95-HeLa, 14 wt-HeLa)
function sens_scsh(theta, scsh_rows, experiment_of_row)
    F, G = zeros(2), [zeros(35), zeros(35)]
    for (row, e) in zip(scsh_rows, experiment_of_row)
        Dx, Dv = exp(theta[24+row.k]), exp(theta[34])
        res = (row.C - Dx - Dv) / row.se
        F[e] += 0.5 * res^2 + log(row.se) + 0.5 * log(2pi)
        G[e][24+row.k] += -res / row.se * Dx
        G[e][34] += -res / row.se * Dv
    end
    F, G
end
