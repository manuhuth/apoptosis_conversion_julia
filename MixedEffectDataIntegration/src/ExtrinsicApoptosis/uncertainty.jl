# Post-fit uncertainty of an estimate xi_hat (log_xi, entry 22 = logit(alpha / lin_alpha_max)) of the objective
# F = FOCEI(SCTL) - loglik(PA) - loglik(SCSH), where FOCEI is the objective of first-order conditional estimation with
# interaction:
#   H = observed Hessian of F. The FOCEI block by central differences of the exact NoLimits FOCEI gradient (inner
#       solves started at the modes b, no multistart), the PA and SCSH block by ForwardDiff.
#   M = SCTL scores (per-cell gradients of the weighted FOCEI objective) centred per experiment,
#       n_e / (n_e - 1) sum_i (g_i - g_bar)(g_i - g_bar)', plus the PA and SCSH Fisher information.
#   covariance H^-1 M H^-1 (sandwich).
# The FOCEI internals of NoLimits used here are those of the exact FOCEI gradient of NoLimits (focei_gradient).

dtheta_dxi(xi) = (d = ones(length(xi)); d[22] = 1 - logistic(xi[22]); d)    # Jacobian of to_optimizer_parameters(xi), diagonal

# FOCEI objective, its gradient in xi and the modes at xi with the inner solves started at the modes b
# (b_i = eta_i - beta, 8 per cell, in cell order). cells = indices of the cells to include (default all).
function focei_gradient(datamodel, focei, xi, b; cells = eachindex(b))
    _, batches, constants_cache = NoLimits._build_re_batch_infos(datamodel, NamedTuple())
    batches = NoLimits.REBatchInfo[info for info in batches if only(info.inds) in cells]
    cell_lines = unique(datamodel.df, :ID).c
    cache = NoLimits._init_laplace_eval_cache(length(batches), Float64)
    cache.warm = [b[only(info.inds)] .+ re_means(xi, cell_lines[only(info.inds)]) for info in batches]
    inner = NoLimits._resolve_inner_options(focei.inner, datamodel)
    ll_cache = NoLimits.build_ll_cache(datamodel; ode_args = (), ode_kwargs = NamedTuple(),
                                       serialization = SciMLBase.EnsembleThreads(), force_saveat = true)
    natural = ComponentArray(exp.(to_optimizer_parameters(xi)), getaxes(NoLimits.get_params(datamodel; scale = :untransformed)))
    F, g, modes = NoLimits._laplace_objective_and_grad(datamodel, batches, natural, constants_cache, ll_cache, cache;
                                                   inner, hessian = focei.hessian, cache_opts = focei.cache,
                                                   multistart = NoLimits._resolve_multistart_options(focei.multistart, inner),
                                                   rng = Random.Xoshiro(1), hmode = NoLimits._FOCEIHess(true))
    b_new = copy(b)
    for (k, info) in enumerate(batches)
        b_new[only(info.inds)] = modes[k] .- re_means(xi, cell_lines[only(info.inds)])
    end
    F, collect(g) .* collect(natural) .* dtheta_dxi(xi), b_new    # g is the gradient in the natural parameters
end

# Columns js of the FOCEI Hessian by central differences with step h (not symmetrised). The inner solves at
# xi +- h e_j start at the modes at xi (refined from b). focei needs an exact
# Newton inner solve to gradient 1e-10. The FOCEI gradient of NoLimits still changes by about 1e-4 in some
# entries for any perturbation of koF (entry 4) at the weighted optimum, so h = 1e-4 gives difference quotients
# asymmetric by 0.5. h = 1e-2 gives asymmetry below 1e-4 there.
function focei_hessian_columns(datamodel, focei, xi, b, js; h = 1e-2)
    b = focei_gradient(datamodel, focei, xi, b)[3]
    reduce(hcat, map(js) do j
        e = zeros(length(xi)); e[j] = h
        (focei_gradient(datamodel, focei, xi .+ e, b)[2] .- focei_gradient(datamodel, focei, xi .- e, b)[2]) ./ (2h)
    end)
end

# Hessian of the extra objective -(loglik(PA) + loglik(SCSH)) in xi (PA means keywords of PA_loglikelihood).
extra_hessian(xi, pa = load_pa(), scsh = load_scsh(); pa_kwargs...) =
    ForwardDiff.hessian(x -> -(PA_loglikelihood(x, pa; pa_kwargs...) + SCSH_loglikelihood(x, scsh)), xi)

# Per-cell gradients of the weighted FOCEI objective in xi (35 x n_cells). Their sum is the FOCEI gradient.
function focei_scores(datamodel, focei, xi, b)
    scores = zeros(length(xi), length(b))
    Threads.@threads :greedy for i in eachindex(b)    # one cell per call, each call with its own caches
        scores[:, i] = focei_gradient(datamodel, focei, xi, b; cells = [i])[2]
    end
    scores
end

# Meat M of the sandwich (see top). The SCTL experiments are the groups of cell line and dose.
function sandwich_meat(datamodel, focei, xi, b, pa = load_pa(), scsh = load_scsh(); means = :gauss_hermite,
                       scores = focei_scores(datamodel, focei, xi, b))
    cells = unique(datamodel.df, :ID)
    M = zeros(length(xi), length(xi))
    for group in unique(zip(cells.c, cells.L))
        G = scores[:, findall(==(group), collect(zip(cells.c, cells.L)))]
        n_e = size(G, 2)
        G = G .- sum(G; dims = 2) ./ n_e
        M .+= n_e / (n_e - 1) .* (G * G')
    end
    for experiment in pa.tc
        J = ForwardDiff.jacobian(x -> vec(PA_tc_means(x, experiment; means)), xi)
        M .+= J' * (J ./ vec(experiment.sigma) .^ 2)
    end
    for experiment in pa.t0
        J = ForwardDiff.jacobian(x -> Vector(PA_t0_means(x, experiment; means)), xi)
        M .+= J' * (J ./ experiment.sigma .^ 2)
    end
    J = ForwardDiff.jacobian(x -> [exp(x[24 + v.k]) + exp(x[34]) for v in scsh], xi)    # SCSH variances D_X + D_V
    M .+ J' * (J ./ [v.se for v in scsh] .^ 2)
end
