# Conditional-mode (inner optimization) robustness at the fitted population parameters (Figure S2).
# Uses the NoLimits inner solver and likelihood of the production fit, with no outer fitting. The population
# vector is the weighted all-data apoptosis estimate and its saved modes
# (../fits/results/all/{parameter_estimate.txt,random_effect_modes.csv}).
# Each of the 160 measured cells receives 500 independent draws from its fitted random-effect prior
# (seed 20261030 + cell); each draw is refined by the inner Newton trust-region solver. Two diagnostic solves
# per cell (from the stored mode and from the prior mean) are added, 502 solves per cell.
# Reads:  ../fits/results/all/{parameter_estimate.txt,random_effect_modes.csv}, package data (sctl_events.csv).
# Writes: results/cell_<ddd>.csv, one file per cell (set OUTPUT to change the folder).
# Run (from this folder; one cell per thread):
#   julia -t 8 --project=../../MixedEffectDataIntegration study.jl
# Then python3 analyse.py recomputes results/per_cell.csv, results/summary.json and the figure.
using MixedEffectDataIntegration.ExtrinsicApoptosis
const EA = ExtrinsicApoptosis
using NoLimits, ComponentArrays, OrdinaryDiffEq, SciMLBase
using CSV, DataFrames, Random, ForwardDiff, LinearAlgebra, Printf
BLAS.set_num_threads(1)

const ROOT = @__DIR__
const FITS = joinpath(ROOT, "..", "fits", "results", "all")
const OUT = get(ENV, "OUTPUT", joinpath(ROOT, "results"))
const N_STARTS = 500
const CELLS = 1:160
const SEED = 20261030
mkpath(OUT)

xi = parse.(Float64, readlines(joinpath(FITS, "parameter_estimate.txt")))
saved_b = [parse.(Float64, split(l, ',')) for l in readlines(joinpath(FITS, "random_effect_modes.csv"))]
model = set_solver_config(EA.apoptosis_model(); alg = Tsit5(), fallback_alg = AutoVern7(Rodas5P()),
    stiffness_check = 2e4, saveat_mode = :saveat,
    kwargs = (; abstol = 1e-8, reltol = 1e-12, maxiters = 10^4), fallback_kwargs = (; maxiters = 10^5))
dm = EA.data_model(model; weighted = true)
axs = getaxes(get_params(dm; scale = :untransformed))
theta = ComponentArray(exp.(EA.to_optimizer_parameters(xi)), axs)
_, batches, constants = NoLimits._build_re_batch_infos(dm, NamedTuple())
@assert length(batches) == 160 && length(saved_b) == 160
cache = NoLimits.build_ll_cache(dm; ode_args = (), ode_kwargs = NamedTuple(),
    serialization = EnsembleSerial(), force_saveat = true)
adcache = NoLimits._init_laplace_ad_cache(length(batches))
inner = NewtonInner(; curvature = FisherInformationCurvature(true), x_abstol = 1e-10,
    g_abstol = 1e-8, maxiters = 1000, globalization = :trust_region)
cell_lines = unique(dm.df, :ID).c
events = sort(CSV.read(joinpath(EA.data_dir, "sctl_events.csv"), DataFrame), [:experiment, :cell])

println("SETUP complete, cells=$(length(CELLS)), starts=$N_STARTS"); flush(stdout)

function study_cell(cell)
    file = joinpath(OUT, @sprintf("cell_%03d.csv", cell))
    bi = only(findall(info -> only(info.inds) == cell, batches))
    info = batches[bi]
    ctx = NoLimits._safe_theta_ctx(dm, info, theta, cache)
    mu = NoLimits._laplace_default_b0(dm, info, theta, constants, cache; tctx = ctx)
    is_cd95 = cell_lines[cell] == 1
    idx_p = is_cd95 ? EA.idx_p_CD95 : EA.idx_p_wt
    idx_b = is_cd95 ? EA.idx_b_CD95 : EA.idx_b_wt
    manual_mu = xi[idx_p[12:19]]
    sd = sqrt.(exp.(xi[24 .+ idx_b]))
    @assert length(mu) == 8 && maximum(abs.(mu .- manual_mu)) < 1e-8
    prior(eta) = NoLimits.__re_logpdf_batch(dm, info, theta, eta, constants, cache; tctx = ctx)
    prior_mu = prior(mu)
    for j in 1:8
        shifted = copy(mu); shifted[j] += sd[j]
        @assert isapprox(prior(shifted) - prior_mu, -0.5; atol = 1e-8)
    end
    f(eta) = NoLimits._laplace_logf_batch(dm, info, theta, eta, constants, cache; tctx = ctx)
    starts = NoLimits._laplace_sample_b0s(dm, info, theta, constants, cache,
        Xoshiro(SEED + cell), N_STARTS, :random; tctx = ctx)
    inputs = vcat([("stored", 0, mu + saved_b[cell]), ("prior_mean", 0, mu)],
                  [("random", j, starts[j]) for j in 1:N_STARTS])
    rows = NamedTuple[]
    for (kind, start, eta0) in inputs
        wall = time(); error_text = ""; eta = fill(NaN, 8); logf = -Inf; gnorm = Inf
        initial = try f(eta0) catch; -Inf end
        try
            sol = NoLimits._laplace_solve_batch!(dm, info, theta, constants, cache, adcache, bi, copy(eta0);
                optimizer = inner, optim_kwargs = (; maxiters = 1000), tctx = ctx)
            eta = collect(Float64, sol.u)
            logf = f(eta)
            gnorm = isfinite(logf) ? maximum(abs, ForwardDiff.gradient(f, eta)) : Inf
        catch err
            error_text = replace(sprint(showerror, err), '\n' => ' ')
        end
        z = (eta .- mu) ./ sd
        row = merge((; cell, experiment = events.experiment[cell], kind, start,
            seed = SEED + cell, log_joint_density_initial = initial, log_joint_density = logf, gradient_norm = gnorm,
            finite = isfinite(logf), seconds = time() - wall, error = error_text),
            NamedTuple{Tuple(Symbol("eta", j) for j in 1:8)}(Tuple(eta)),
            NamedTuple{Tuple(Symbol("z", j) for j in 1:8)}(Tuple(z)))
        push!(rows, row)
        @printf("cell %03d %-10s %3d logf %.9f |g| %.2e %.3f s %s\n", cell, kind, start, logf, gnorm, row.seconds, error_text)
        flush(stdout)
    end
    @assert count(r -> r.kind == "random", rows) == N_STARTS
    CSV.write(file, DataFrame(rows))
end

Threads.@threads :greedy for cell in CELLS
    study_cell(cell)
end
println("FINISHED $(length(CELLS)) cells x $N_STARTS independent prior starts")
