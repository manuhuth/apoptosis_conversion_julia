"""
Conversion reaction model on the core of MixedEffectDataIntegration: the NoLimits model of the synthetic SCTL
data, the population-average (PA) and snapshot (SCSH) log-likelihoods (extra objective) and helpers for the fit in
the scripts in conversion_reaction_model/fits.
"""
module ConversionReaction

using CSV, DataFrames, Distributions, ForwardDiff, OrdinaryDiffEq, SciMLBase, StaticArrays
using ComponentArrays: ComponentArray, getaxes
using Random: Xoshiro
using NoLimits
import ..MixedEffectDataIntegration
using ..MixedEffectDataIntegration: quadrature_points, output_means, normal_loglik, extra_objective,
                                    focei_objective, save_result, sandwich_covariance, sandwich_se

include("model.jl")
include("data.jl")
include("likelihood.jl")
include("fit.jl")
include("simulate.jl")
include("uncertainty.jl")

export conversion_model, data_model, pa_scsh_objective, theta_lb, theta_ub, clamp_inside, read_starts,
       focei_objective, cell_b, save_result, log_xi_true, simulate_data, write_data, sctl_long, pa_data, scsh_data,
       focei_gradient, focei_hessian_columns, focei_scores, extra_hessian, sandwich_meat, sandwich_covariance,
       sandwich_se

end
