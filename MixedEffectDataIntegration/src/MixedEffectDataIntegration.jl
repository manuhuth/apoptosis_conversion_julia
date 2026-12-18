"""
Mixed-effect models of single-cell time-lapse (SCTL) data fitted with NoLimits, with population-average (PA) and
snapshot (SCSH) data as extra objective. The top level holds the parts shared by the models: the quadrature
rules and moments of model outputs over random effects, the PA and SCSH log-likelihood terms, the extra
objective and the weighting switch. Each model is a submodule (`ExtrinsicApoptosis`).
"""
module MixedEffectDataIntegration

using DataFrames: DataFrame
using StaticArrays: SVector
using LinearAlgebra: eigen, SymTridiagonal, Symmetric, diag
using NoLimits: DataModel, fit_model
using Random: Xoshiro

include("population_average.jl")
include("fit.jl")

include("ExtrinsicApoptosis/ExtrinsicApoptosis.jl")
include("ConversionReaction/ConversionReaction.jl")

end
