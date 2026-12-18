# Conditional-mode (inner optimization) robustness at population vectors away from the optimum
# (Supplementary Results, "Inner optimization away from the fitted estimate"). Same NoLimits inner solver, likelihood and
# draws as ../figS2_inner_robustness/study.jl, no outer fitting.
# One run = one population vector THETA (data/xi_<THETA>.txt or start_points_600/start_<k>.txt, log_xi with entry 22 =
# logit(alpha / lin_alpha_max)). The five vectors of data/thetas.txt are start334 (the start of the run that gave the
# weighted estimate), start276 and start355 (a typical and a far start, by the objective at the start point), and
# iter010_334 and iter170_334 (iterates 10 and 170 of the run from start 334).
# Starts per cell (160 cells):
#   prior_mean  the default inner start of NoLimits (the prior mean), the start of a run without inner multistart
#   accepted_warm_starts  the draws the production inner multistart (AcceptedWarmStarts, seed 0, initial_multistart) takes at
#               this vector: 25 Latin-hypercube prior draws, screened by objective, up to 3 at distance > 2 prior SDs
#   random      500 independent draws from the random-effect prior at this vector (seed 20261030 + cell, as in
#               the study at the optimum, so the underlying random numbers are common to all vectors)
# Reads:  the vector of THETA, package data (sctl_events.csv).
# Writes: results/raw/<THETA>/cell_<ddd>.csv, one file per cell (set OUTPUT to change the folder). These raw files are
#         not shipped; analyse.py summarizes them into results/per_cell.csv.
# Run, one vector (from this folder; one cell per thread):
#   THETA=start276 julia -t 8 --project=../../MixedEffectDataIntegration study.jl
# All five vectors of data/thetas.txt:  bash run_local.sh
using MixedEffectDataIntegration.ExtrinsicApoptosis
const EA = ExtrinsicApoptosis
using NoLimits, ComponentArrays, OrdinaryDiffEq, SciMLBase, Distributions
using CSV, DataFrames, Random, ForwardDiff, LinearAlgebra, Printf
BLAS.set_num_threads(1)

const ROOT = @__DIR__
const THETA = ENV["THETA"]
# start<k> = start k of the 600 start points of the package data; the iterates iter<i>_334 are in data/
const THETA_FILE = startswith(THETA, "start") ? joinpath(EA.data_dir, "start_points_600", "start_$(THETA[6:end]).txt") : joinpath(ROOT, "data", "xi_$THETA.txt")
const OUT = get(ENV, "OUTPUT", joinpath(ROOT, "results", "raw", THETA))
const N_STARTS = 500
const CELLS = 1:160
const SEED = 20261030
mkpath(OUT)

# as in the production fit: start clamped 1e-8 inside the bounds (no-op for the trace iterates)
theta_log = EA.clamp_inside(EA.to_optimizer_parameters(EA.read_start(THETA_FILE)))
xi = EA.from_optimizer_parameters(theta_log)
model = set_solver_config(EA.apoptosis_model(); alg = Tsit5(), fallback_alg = AutoVern7(Rodas5P()),
    stiffness_check = 2e4, saveat_mode = :saveat,
    kwargs = (; abstol = 1e-8, reltol = 1e-12, maxiters = 10^4), fallback_kwargs = (; maxiters = 10^5))
dm = EA.data_model(model; weighted = true)
axs = getaxes(get_params(dm; scale = :untransformed))
theta = ComponentArray(exp.(theta_log), axs)
_, batches, constants = NoLimits._build_re_batch_infos(dm, NamedTuple())
@assert length(batches) == 160
cache = NoLimits.build_ll_cache(dm; ode_args = (), ode_kwargs = NamedTuple(),
    serialization = EnsembleSerial(), force_saveat = true)
adcache = NoLimits._init_laplace_ad_cache(length(batches))
# production inner solver (g_abstol 1e-8 is the NewtonInner default)
inner = NewtonInner(; curvature = FisherInformationCurvature(true), x_abstol = 1e-10,
    g_abstol = 1e-8, maxiters = 1000, globalization = :trust_region)
ws = AcceptedWarmStarts(; multistart_every = 10, initial_multistart = true, refresh = false, seed = 0)
cell_lines = unique(dm.df, :ID).c
events = sort(CSV.read(joinpath(EA.data_dir, "sctl_events.csv"), DataFrame), [:experiment, :cell])

println("SETUP complete, theta=$THETA, cells=$(length(CELLS)), starts=$N_STARTS"); flush(stdout)

function study_cell(cell)
    file = joinpath(OUT, @sprintf("cell_%03d.csv", cell))
    bi = only(findall(info -> only(info.inds) == cell, batches))
    info = batches[bi]
    ctx = NoLimits._safe_theta_ctx(dm, info, theta, cache)
    mu = NoLimits._laplace_default_b0(dm, info, theta, constants, cache; tctx = ctx)
    is_cd95 = cell_lines[cell] == 1
    idx_p = is_cd95 ? EA.idx_p_CD95 : EA.idx_p_wt
    idx_b = is_cd95 ? EA.idx_b_CD95 : EA.idx_b_wt
    sd = sqrt.(exp.(xi[24 .+ idx_b]))
    @assert length(mu) == 8 && maximum(abs.(mu .- xi[idx_p[12:19]])) < 1e-8
    prior(eta) = NoLimits.__re_logpdf_batch(dm, info, theta, eta, constants, cache; tctx = ctx)
    prior_mu = prior(mu)
    for j in 1:8
        shifted = copy(mu); shifted[j] += sd[j]
        @assert isapprox(prior(shifted) - prior_mu, -0.5; atol = 1e-8)
    end
    f(eta) = NoLimits._laplace_logf_batch(dm, info, theta, eta, constants, cache; tctx = ctx)
    # draws taken by the production multistart, as NoLimits._laplace_accepted_multistart_batch! with from_default
    margs = NoLimits._laplace_prior_marginals(dm, info, theta, cache, ctx)
    sdm = std.(margs)
    @assert maximum(abs.(sdm .- sd)) < 1e-8
    draws = NoLimits._aws_draws(NoLimits._aws_rng(ws, info, bi), margs, ws.n_draw, ws.u_min)
    J = [(v = f(b); isfinite(v) ? -v : Inf) for b in draws]
    taken, accepted_warm_starts = [collect(Float64, mu)], Tuple{String, Int, Vector{Float64}}[]
    for m in sortperm(J)
        (isfinite(J[m]) && length(taken) <= ws.n_local) || break
        if all(b -> sqrt(sum(abs2, (draws[m] .- b) ./ sdm)) > ws.d_min, taken)
            push!(taken, draws[m]); push!(accepted_warm_starts, ("accepted_warm_starts", m, draws[m]))
        end
    end
    starts = NoLimits._laplace_sample_b0s(dm, info, theta, constants, cache,
        Xoshiro(SEED + cell), N_STARTS, :random; tctx = ctx)
    inputs = vcat([("prior_mean", 0, mu)], accepted_warm_starts, [("random", j, starts[j]) for j in 1:N_STARTS])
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
        row = merge((; theta = THETA, cell, experiment = events.experiment[cell], kind, start,
            seed = SEED + cell, log_joint_density_initial = initial, log_joint_density = logf,
            gradient_norm = gnorm,
            finite = isfinite(logf), seconds = time() - wall, error = error_text),
            NamedTuple{Tuple(Symbol("eta", j) for j in 1:8)}(Tuple(eta)),
            NamedTuple{Tuple(Symbol("z", j) for j in 1:8)}(Tuple(z)))
        push!(rows, row)
        @printf("%s cell %03d %-10s %3d logf %.9f |g| %.2e %.3f s %s\n", THETA, cell, kind, start, logf, gnorm,
            row.seconds, error_text)
        flush(stdout)
    end
    @assert count(r -> r.kind == "random", rows) == N_STARTS
    CSV.write(file, DataFrame(rows))
end

Threads.@threads :greedy for cell in CELLS
    study_cell(cell)
end
println("FINISHED $THETA $(length(CELLS)) cells x $N_STARTS independent prior starts")
