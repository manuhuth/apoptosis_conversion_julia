# Building blocks of the NoLimits fit (conversion_reaction_model/fits/fit_conversion_one_start.jl). The optimizer works in log_xi directly.
# Bounds: k1, k2, s, tau in [1e-5, 1e3], variances D in [1e-5, 1].

const theta_lb = fill(log(1e-5), 7)
const theta_ub = [fill(log(1e3), 4); zeros(3)]
clamp_inside(theta) = clamp.(theta, theta_lb .+ 1e-8, theta_ub .- 1e-8)

# DataModel of the SCTL data (core data_model). weighted: each cell enters with the weight 1/N, PA and SCSH
# (extra objective) with weight 1. sctl: SCTL data in long format (load_sctl, sctl_long), default the dataset of the package.
data_model(model; weighted, sctl = load_sctl()) = MixedEffectDataIntegration.data_model(model, sctl; weighted)

# Extra objective of the fit: -(PA + SCSH log-likelihood) at the NoLimits parameters theta = log_xi. PA and SCSH
# means by Gauss-Hermite quadrature with `nodes` nodes per dimension (likelihood.jl).
# pa = nothing or scsh = nothing leaves that dataset out (data combinations).
function pa_scsh_objective(pa = load_pa(), scsh = load_scsh(); nodes = 12)
    pa === nothing && scsh === nothing && error("PA and SCSH both left out: no extra objective")
    extra_objective(identity) do log_xi
        pa === nothing ? SCSH_loglikelihood(log_xi, scsh; nodes) :
        scsh === nothing ? PA_loglikelihood(log_xi, pa; nodes) :
        PA_loglikelihood(log_xi, pa; nodes) + SCSH_loglikelihood(log_xi, scsh; nodes)
    end
end

# Modes b_i = eta_i - beta of a fit result, in cell order (k1, k2, tau per cell).
function cell_b(datamodel, result, log_xi)
    _, batches, _ = NoLimits.build_re_batch_infos(datamodel, NamedTuple())
    modes = NoLimits.get_eb_modes(result.result)
    b = Vector{Vector{Float64}}(undef, length(batches))
    for (batch, info) in enumerate(batches)
        b[only(info.inds)] = collect(modes[batch]) .- log_xi[[1, 2, 4]]
    end
    b
end
