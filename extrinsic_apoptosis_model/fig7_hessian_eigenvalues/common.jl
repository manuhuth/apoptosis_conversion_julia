# Shared setup of refit.jl and hessian_mc.jl (included by them, not run alone): data combination, data model, first-order
# conditional estimation with interaction (FOCEI) settings, fit files and the mode selection rule. Same objective and
# settings as hessian.jl.
# Arguments of the including script: ARGS[1] = data combination (sctl_scsh, sctl_pa, cd95, all), ARGS[2] = start number K.
# Reads the multistart fit of the start from data/multistart_fit_<combination>.
#
# Mode selection rule (one rule for fit, final objective and Hessian). For every cell the candidate starts are
#   1. the warm start (the current mode, or the mode at the point the evaluation is continued from),
#   2. the library of distinct modes found before for this cell (at most N_LIB, best joint density first),
#   3. n_prior draws from the cell's random-effect prior at xi (NoLimits._laplace_sample_b0s, :random), RNG
#      Xoshiro(SEED + cell), so the draws are the same at every call (common random numbers, threads do not matter).
# Each start is refined by the inner optimizer of the FOCEI object, and the mode with the largest joint log density
# log p(y_i, b_i | xi) (NoLimits._laplace_logf_batch) is selected. The warm mode is kept unless another one is better by
# more than TOL_SWITCH, so solver noise on the same branch never switches. Selection never uses the FOCEI contribution.
using MixedEffectDataIntegration.ExtrinsicApoptosis: apoptosis_model, data_model, data_dir, load_sctl, load_pa, load_scsh,
                                                    PA_loglikelihood, SCSH_loglikelihood, read_start, focei_gradient,
                                                    to_optimizer_parameters, from_optimizer_parameters, theta_lb, theta_ub, clamp_inside, dtheta_dxi
using MixedEffectDataIntegration.ExtrinsicApoptosis: re_means
using NoLimits
using NoLimits: set_solver_config, FOCEI, NewtonInner, ExactHessianCurvature, FisherInformationCurvature, get_params
using ComponentArrays: ComponentArray, getaxes
using OrdinaryDiffEq: Tsit5, AutoVern7, Rodas5P
using SciMLBase: EnsembleSerial
using Random: Xoshiro
using ForwardDiff
using CSV, DataFrames

const COMB = ARGS[1]
const K = parse(Int, ARGS[2])
const COMBS = Dict(    # experiments (DATA), fixed entries (FIXED)
    "sctl_scsh" => ([1, 2, 3, 4, 5, 6, 7, 8, 13, 14], Int[]),
    "sctl_pa"   => ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], Int[]),
    "cd95"      => ([1, 2, 3, 4, 9, 10, 11, 13, 14], [13, 18, 20, 31, 33]),
    "all"       => (collect(1:14), Int[]))
const DATA, FIXED = COMBS[COMB]
const FREE = setdiff(1:35, FIXED)
const SEED = 20261031
const TOL_SWITCH = 1e-4    # joint log density units, the near-best gap of the inner robustness study
const N_LIB = 5
# FIX_MODE_CELLS (e.g. "160", default empty): these cells keep the warm mode in select_modes (no library, no prior draws),
# so the objective stays on their committed branch (used for cell 160 of sctl_scsh).
const FIX_MODE_CELLS = parse.(Int, split(get(ENV, "FIX_MODE_CELLS", ""), ","; keepempty = false))

# multistart fit: data/multistart_fit_<COMB> holds parameter_estimate_<K>.txt, random_effect_modes_<K>.csv and trace_<K>.csv.
# The estimate and modes of the best start of a row are stored once, in ../fits/results/<row>/{parameter_estimate.txt,random_effect_modes.csv}
const FIT_DIR = joinpath(@__DIR__, "data", "multistart_fit_$COMB")
function fit_file(kind, ext)
    f = joinpath(FIT_DIR, "$(kind)_$K.$ext")
    isfile(f) ? f : joinpath(@__DIR__, "..", "fits", "results", COMB, kind == "parameter_estimate" ? "parameter_estimate.txt" : "random_effect_modes.csv")
end
read_b(file) = [parse.(Float64, split(l, ",")) for l in filter(!isempty, readlines(file))]
last_objective(file) = parse(Float64, split(last(filter(!isempty, readlines(file))), ",")[3])

# data subsets, as in the multistart fits and hessian.jl
const PA = let pa_all = load_pa(); (tc = pa_all.tc[[e in DATA for e in (9, 10)]], t0 = pa_all.t0[[e in DATA for e in (11, 12)]]) end
const SCSH = load_scsh()[[e in DATA for e in CSV.read(joinpath(data_dir, "scsh.csv"), DataFrame).experiment]]
const HAS_PA, HAS_SCSH = !isempty(PA.tc) || !isempty(PA.t0), !isempty(SCSH)
log_likelihood_pa_scsh(x) = (HAS_PA ? PA_loglikelihood(x, PA) : zero(eltype(x))) + (HAS_SCSH ? SCSH_loglikelihood(x, SCSH) : zero(eltype(x)))

const MODEL = set_solver_config(apoptosis_model(); alg = Tsit5(), fallback_alg = AutoVern7(Rodas5P()), stiffness_check = 2e4,
                                saveat_mode = :saveat, kwargs = (; abstol = 1e-8, reltol = 1e-12, maxiters = 10^4),
                                fallback_kwargs = (; maxiters = 10^5))
const DM = let events = sort(CSV.read(joinpath(data_dir, "sctl_events.csv"), DataFrame), [:experiment, :cell]), sctl = load_sctl()
    data_model(MODEL, sctl[[events.experiment[parse(Int, id[2:end])] in DATA for id in sctl.ID], :]; weighted = true)
end
const AXES = getaxes(get_params(DM; scale = :untransformed))
const BATCHES, CONSTANTS = let (_, bs, c) = NoLimits._build_re_batch_infos(DM, NamedTuple()); (bs, c) end
const CELL_LINES = unique(DM.df, :ID).c
const N_CELLS = length(BATCHES)
sort([only(info.inds) for info in BATCHES]) == 1:N_CELLS || error("batches are not one cell each")

# FOCEI of the fit (multistart fit: Gauss-Newton trust-region inner solve, inner_grad_tol 1e-4) and of the Hessian
# (hessian.jl: exact-Hessian TR Newton, g_abstol 1e-10, x_abstol 1e-10). No NoLimits multistart in either.
const FOCEI_FIT = FOCEI(; inner_grad_tol = 1e-4, multistart_n = 0, multistart_k = 0,
                        inner_optimizer = NewtonInner(; curvature = FisherInformationCurvature(true), x_abstol = 1e-10,
                                                      maxiters = 1000, globalization = :trust_region))
const FOCEI_EXACT = FOCEI(; inner_grad_tol = 1e-10, multistart_n = 0, multistart_k = 0,
                          inner_optimizer = NewtonInner(; curvature = ExactHessianCurvature(), g_abstol = 1e-10,
                                                        x_abstol = 1e-10, maxiters = 100, globalization = :trust_region))

# Mode selection at xi (see top). b: current modes (b_i = eta_i - mean), library: per cell a vector of eta.
# Returns the selected b, the per-cell table and the updated library.
function select_modes(focei, xi, b, library; n_prior)
    inner = NoLimits._resolve_inner_options(focei.inner, DM)
    theta = ComponentArray(to_optimizer_parameters(xi), AXES)
    n_chunks = Threads.nthreads()
    b_new, lib_new, rows = copy(b), Vector{Vector{Vector{Float64}}}(undef, N_CELLS), Vector{NamedTuple}(undef, N_CELLS)
    Threads.@threads :static for c in 1:n_chunks
        cache = NoLimits.build_ll_cache(DM; ode_args = (), ode_kwargs = NamedTuple(), serialization = EnsembleSerial(),
                                        force_saveat = true)
        ad = NoLimits._init_laplace_ad_cache(N_CELLS)
        for bi in c:n_chunks:N_CELLS    # batch bi holds cell i
            info = BATCHES[bi]
            i = only(info.inds)
            ctx = NoLimits._safe_theta_ctx(DM, info, theta, cache)
            mu = re_means(xi, CELL_LINES[i])
            logf(eta) = (f = NoLimits._laplace_logf_batch(DM, info, theta, eta, CONSTANTS, cache; tctx = ctx); isfinite(f) ? f : -Inf)
            starts = i in FIX_MODE_CELLS ? [mu .+ b[i]] :    # fixed cell, only the warm mode
                     vcat([mu .+ b[i]], library[i],
                          NoLimits._laplace_sample_b0s(DM, info, theta, CONSTANTS, cache, Xoshiro(SEED + i), n_prior, :random; tctx = ctx))
            modes = map(starts) do eta0
                eta = try
                    collect(Float64, NoLimits._laplace_solve_batch!(DM, info, theta, CONSTANTS, cache, ad, bi, collect(Float64, eta0);
                                     optimizer = inner.optimizer, optim_kwargs = inner.kwargs, adtype = inner.adtype, tctx = ctx).u)
                catch err
                    err isa DomainError || err isa ArgumentError || err isa ErrorException || rethrow(err)
                    fill(NaN, length(mu))
                end
                (eta = eta, f = all(isfinite, eta) ? logf(eta) : -Inf)
            end
            f = [m.f for m in modes]
            best = argmax(f)
            pick = f[best] > f[1] + TOL_SWITCH ? best : 1
            b_new[i] = modes[pick].eta .- mu
            lib = Vector{Float64}[]    # distinct finite modes, best first
            for m in sortperm(f; rev = true)
                (isfinite(f[m]) && length(lib) < N_LIB) || break
                all(e -> maximum(abs.(e .- modes[m].eta)) > 1e-2, lib) && push!(lib, modes[m].eta)
            end
            lib_new[i] = i in FIX_MODE_CELLS ? library[i] : lib    # a fixed cell keeps its library for fixed_gap
            rows[i] = (cell = i, n_starts = length(starts), logf_warm = f[1], logf_best = f[pick],
                       gain = f[pick] - f[1], switched = pick != 1, kind = pick == 1 ? "warm" :
                       pick <= 1 + length(library[i]) ? "library" : "prior",
                       n_near_best = count(>=(f[best] - 1e-4), f), n_distinct = length(lib),
                       shift = maximum(abs.(modes[pick].eta .- modes[1].eta)))
        end
    end
    b_new, DataFrame(rows), lib_new
end
# For a fixed cell i: A = its mode at xi from the warm b, B = the best other library mode (refined at xi, more than 1e-2
# from A). Returns gap = log f(B) - log f(A) and dF = F(B) - F(A), the change of the FOCEI objective if cell i were on B.
function fixed_gap(focei, xi, b, library, i)
    mu = re_means(xi, CELL_LINES[i])
    FA, _, bA = focei_gradient(DM, focei, xi, b; cells = [i])
    info = BATCHES[findfirst(x -> only(x.inds) == i, BATCHES)]
    cache = NoLimits.build_ll_cache(DM; ode_args = (), ode_kwargs = NamedTuple(), serialization = EnsembleSerial(), force_saveat = true)
    logf(eta) = NoLimits._laplace_logf_batch(DM, info, ComponentArray(to_optimizer_parameters(xi), AXES), eta, CONSTANTS, cache)
    best = (gap = -Inf, dF = NaN)
    for eta in library[i]
        bB = copy(b); bB[i] = eta .- mu
        FB, _, bB = focei_gradient(DM, focei, xi, bB; cells = [i])
        maximum(abs.(bB[i] .- bA[i])) > 1e-2 || continue    # refined back to A
        gap = logf(bB[i] .+ mu) - logf(bA[i] .+ mu)
        gap > best.gap && (best = (gap = gap, dF = FB - FA))
    end
    best
end
no_library() = [Vector{Float64}[] for _ in 1:N_CELLS]
write_library(file, lib) = open(file, "w") do io
    for i in 1:N_CELLS, (r, eta) in enumerate(lib[i])
        println(io, join([i; r; eta], ","))
    end
end
function read_library(file)
    lib = no_library()
    for l in filter(!isempty, readlines(file))
        v = parse.(Float64, split(l, ","))
        push!(lib[Int(v[1])], v[3:end])
    end
    lib
end
write_b(file, b) = write(file, join((join(x, ",") for x in b), "\n") * "\n")
