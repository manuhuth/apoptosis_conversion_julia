# Building blocks of the NoLimits fit (extrinsic_apoptosis_model/fits/fit_one_start.jl).
# The optimizer works in the parameters theta = log_xi except entry 22, which is log alpha.
# Bounds: rates, amounts, V, s_G, s_C in [1e-5, 1e5], alpha in
# [1e-4, lin_alpha_max], variances D in [1e-4, 1].

logistic(x) = 1 / (1 + exp(-x))
logit(p)    = log(p / (1 - p))
from_optimizer_parameters(theta) = (y = collect(theta); y[22] = logit(exp(theta[22]) / lin_alpha_max); y)    # theta -> log_xi
to_optimizer_parameters(xi) = (y = collect(xi); y[22] = log(lin_alpha_max * logistic(xi[22])); y)          # log_xi -> theta
const theta_lb = [fill(log(1e-5), 21); log(1e-4); fill(log(1e-5), 2); fill(log(1e-4), 11)]
const theta_ub = [fill(log(1e5), 21); log(lin_alpha_max); fill(log(1e5), 2); zeros(11)]
clamp_inside(theta) = clamp.(theta, theta_lb .+ 1e-8, theta_ub .- 1e-8)

# DataModel of the SCTL data (core data_model). weighted: each cell enters with the weight 1/N_s of its
# experiment (weights column w), PA and SCSH (extra objective) with weight 1.
data_model(model; weighted) = data_model(model, load_sctl(); weighted)

# Extra objective of the fit: -(PA + SCSH log-likelihood) at the NoLimits parameters theta. PA means by
# pa_means = :sigma_points or :gauss_hermite with pa_nodes nodes per dimension (likelihood.jl, pa_points and
# PA_loglikelihood).
function pa_scsh_objective(pa = load_pa(), scsh = load_scsh(); pa_means = :gauss_hermite, pa_nodes = 6)
    pa_means in pa_means_options || error("PA means $pa_means: use one of $pa_means_options")
    extra_objective(from_optimizer_parameters) do xi
        PA_loglikelihood(xi, pa; means = pa_means, nodes = pa_nodes) + SCSH_loglikelihood(xi, scsh)
    end
end

# Modes b_i = eta_i - beta of a fit result, in cell order (8 per cell, order of the random effects).
re_means(xi, cell_line) = xi[(cell_line == 1 ? idx_p_CD95 : idx_p_wt)[12:19]]
function cell_b(datamodel, result, xi)
    cell_lines = unique(datamodel.df, :ID).c
    _, batches, _ = NoLimits.build_re_batch_infos(datamodel, NamedTuple())
    modes = NoLimits.get_eb_modes(result.result)
    b = Vector{Vector{Float64}}(undef, length(batches))
    for (batch, info) in enumerate(batches)
        cell = only(info.inds)
        b[cell] = collect(modes[batch]) .- re_means(xi, cell_lines[cell])
    end
    b
end
