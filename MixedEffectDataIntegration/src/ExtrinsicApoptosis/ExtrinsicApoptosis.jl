"""
Extrinsic apoptosis model on the core of MixedEffectDataIntegration: the NoLimits model of the SCTL data, the
data, the population-average (PA) and snapshot (SCSH) log-likelihoods (extra objective), helpers for the fit in
extrinsic_apoptosis_model/fits and the post-fit sandwich covariance.
"""
module ExtrinsicApoptosis

using CSV, DataFrames, Distributions, ForwardDiff, OrdinaryDiffEq, SciMLBase, StaticArrays, Random
using LinearAlgebra: eigvals, Symmetric, diag
using ComponentArrays: ComponentArray, getaxes
using NoLimits
using ..MixedEffectDataIntegration: half_log_2pi, gauss_hermite, sigma_point_weights, quadrature_points, output_means,
                                    output_mean, lognormal_mean, normal_loglik, pa_means_options, extra_objective,
                                    focei_objective, save_result, sandwich_se
import ..MixedEffectDataIntegration: PA_loglikelihood, SCSH_loglikelihood, data_model

include("likelihood.jl")
include("data.jl")
include("model.jl")
include("fit.jl")
include("uncertainty.jl")
include("simulate.jl")

export apoptosis_model, data_model, pa_scsh_objective, theta_lb, theta_ub, to_optimizer_parameters, from_optimizer_parameters,
       clamp_inside, read_start,
       focei_objective, cell_b, save_result, focei_gradient, focei_hessian_columns, focei_scores, extra_hessian,
       sandwich_meat, sandwich_se, simulate_data, write_data

end
