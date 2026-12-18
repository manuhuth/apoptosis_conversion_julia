# Post-fit uncertainty of an estimate theta = log_xi of the objective F = FOCEI(SCTL) - loglik(PA) - loglik(SCSH), where FOCEI is
# the objective of first-order conditional estimation with interaction, for the 7 parameters and the one SCTL
# experiment of the conversion model:
#   H = observed Hessian of F. The FOCEI block by central differences of the exact NoLimits FOCEI gradient (inner
#       solves started at the modes b, no multistart), the PA and SCSH block by ForwardDiff.
#   M = SCTL scores (per-cell gradients of the weighted FOCEI objective) centred over the cells,
#       n / (n - 1) sum_i (g_i - g_bar)(g_i - g_bar)', plus the PA and SCSH Fisher information J' J / sigma^2.
#   covariance H^-1 M H^-1 (sandwich_covariance of the core).
# PA and SCSH moments by Gauss-Hermite with `nodes` nodes per dimension, as in the fits.

# FOCEI objective, its gradient in theta and the modes at theta with the inner solves started at the modes b
# (b_i = eta_i - beta, per cell k1, k2, tau, in cell order). cells = indices of the cells to include (default all).
function focei_gradient(datamodel, focei, theta, b; cells = eachindex(b))
    _, batches, constants_cache = NoLimits._build_re_batch_infos(datamodel, NamedTuple())
    batches = NoLimits.REBatchInfo[info for info in batches if only(info.inds) in cells]
    cache = NoLimits._init_laplace_eval_cache(length(batches), Float64)
    cache.warm = [b[only(info.inds)] .+ theta[[1, 2, 4]] for info in batches]
    inner = NoLimits._resolve_inner_options(focei.inner, datamodel)
    ll_cache = NoLimits.build_ll_cache(datamodel; ode_args = (), ode_kwargs = NamedTuple(),
                                       serialization = SciMLBase.EnsembleThreads(), force_saveat = true)
    natural = ComponentArray(exp.(theta), getaxes(get_params(datamodel; scale = :untransformed)))
    F, g, modes = NoLimits._laplace_objective_and_grad(datamodel, batches, natural, constants_cache, ll_cache, cache;
                                                     inner, hessian = focei.hessian, cache_opts = focei.cache,
                                                     multistart = NoLimits._resolve_multistart_options(focei.multistart, inner),
                                                     rng = Xoshiro(1), hmode = NoLimits._FOCEIHess(true))
    b_new = copy(b)
    for (k, info) in enumerate(batches)
        b_new[only(info.inds)] = collect(modes[k]) .- theta[[1, 2, 4]]
    end
    F, collect(g) .* exp.(theta), b_new    # g is the gradient in the natural parameters
end

# Columns js of the FOCEI Hessian by central differences of focei_gradient with step h (not symmetrised), inner
# solves at theta +- h e_j started at the modes at theta (refined from b). focei needs an exact Newton inner solve to
# gradient 1e-10 (NewtonInner(curvature = ExactHessianCurvature(), g_abstol = 1e-10, x_abstol = 0.0)). h = 1e-3: the
# conversion FOCEI gradient carries no noise at that step, the diagonal equals second differences of the value to 7e-5.
function focei_hessian_columns(datamodel, focei, theta, b, js = 1:7; h = 1e-3)
    b = focei_gradient(datamodel, focei, theta, b)[3]
    reduce(hcat, map(js) do j
        e = zeros(length(theta)); e[j] = h
        (focei_gradient(datamodel, focei, theta .+ e, b)[2] .- focei_gradient(datamodel, focei, theta .- e, b)[2]) ./ (2h)
    end)
end

# Hessian in theta of the extra objective of pa_scsh_objective (a function of the natural parameters exp(theta)).
extra_hessian(extra_objective, theta) = ForwardDiff.hessian(x -> extra_objective(exp.(x)), theta)

# Per-cell gradients of the weighted FOCEI objective in theta (7 x n_cells). Their sum is the FOCEI gradient.
function focei_scores(datamodel, focei, theta, b)
    scores = zeros(length(theta), length(b))
    Threads.@threads :greedy for i in eachindex(b)    # one cell per call, each call with its own caches
        scores[:, i] = focei_gradient(datamodel, focei, theta, b; cells = [i])[2]
    end
    scores
end

# Meat M of the sandwich (see top). pa = nothing or scsh = nothing leaves that dataset out, as pa_scsh_objective.
function sandwich_meat(datamodel, focei, theta, b, pa, scsh; nodes = 12,
                       scores = focei_scores(datamodel, focei, theta, b))
    n = size(scores, 2)
    G = scores .- sum(scores; dims = 2) ./ n
    M = n / (n - 1) .* (G * G')
    if pa !== nothing
        J = ForwardDiff.jacobian(x -> x2_moments(x, pa.ts; nodes)[1], theta)
        M .+= J' * (J ./ pa.sigma .^ 2)
    end
    if scsh !== nothing
        J = ForwardDiff.jacobian(x -> x2_mean_variance(x, scsh.ts; nodes)[2], theta)
        M .+= J' * (J ./ scsh.sigma .^ 2)
    end
    M
end
