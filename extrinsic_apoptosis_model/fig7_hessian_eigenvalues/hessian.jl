# Figure 7 rows cd95, sctl_pa, pa_scsh: Hessian of the objective of one data combination over its free parameters at the
# parameter estimate of one start.
#   julia -t 8 --project=../../MixedEffectDataIntegration hessian.jl <COMB> <start k> <outdir>
# COMB in cd95, sctl_pa, pa_scsh (sctl_scsh: hessian_mc.jl; all: hessian_all.jl) with the data subset DATA and the fixed
# entries FIXED of the combination. Reads the parameter estimate, the random effect modes (not pa_scsh) and the final
# objective (last trace line) of the multistart fit from data/multistart_fit_<COMB>/ (best start: ../fits/results/<COMB>/).
# Writes <outdir>/{objective_check.csv, cols/col_<j>.csv, hessian_free.csv, free.csv, eigenvalues.csv}.
# The first-order conditional estimation with interaction (FOCEI) gradient is focei_gradient as in focei_hessian_columns of the
# package (uncertainty.jl), PA and SCSH by ForwardDiff as extra_hessian (with a guard against empty PA or SCSH sets).
#   hessian_free = sym(H_FOCEI[FREE, FREE]) + H_extra[FREE, FREE]
# H_FOCEI column j = central difference of the exact FOCEI gradient, h = 1e-2, inner solves started at the modes at the
# estimate (modes of the fit refined once by the exact inner solve, as focei_hessian_columns). Inner solve: exact-Hessian
# trust-region Newton, g_abstol 1e-10, x_abstol 1e-10.
# Each column is written to <outdir>/cols/col_<j>.csv when done, a rerun computes only the missing ones.
using MixedEffectDataIntegration.ExtrinsicApoptosis: apoptosis_model, data_model, data_dir, load_sctl, load_pa, load_scsh,
                                                    PA_loglikelihood, SCSH_loglikelihood, read_start, focei_gradient
using NoLimits: set_solver_config, FOCEI, NewtonInner, ExactHessianCurvature
using OrdinaryDiffEq: Tsit5, AutoVern7, Rodas5P
using LinearAlgebra: Symmetric, eigvals
using ForwardDiff
using CSV, DataFrames

const COMB, K, outdir = ARGS[1], parse(Int, ARGS[2]), ARGS[3]
const DATA, FIXED = Dict(
    "sctl_pa"   => ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], Int[]),
    "cd95"      => ([1, 2, 3, 4, 9, 10, 11, 13, 14], [13, 18, 20, 31, 33]),
    "pa_scsh"   => ([9, 10, 11, 12, 13, 14], [11, 22, 23, 24, 35]))[COMB]
const FREE = setdiff(1:35, FIXED)
const H_STEP = 1e-2
mkpath(joinpath(outdir, "cols"))

fit = joinpath(@__DIR__, "data", "multistart_fit_$COMB")
# the estimate and modes of the best start of a row are stored once, in ../fits/results/<row>/{parameter_estimate.txt,random_effect_modes.csv}
fit_file(kind, ext, best) = (f = joinpath(fit, "$(kind)_$K.$ext"); isfile(f) ? f : joinpath(@__DIR__, "..", "fits", "results", COMB, best))
xi = read_start(fit_file("parameter_estimate", "txt", "parameter_estimate.txt"))
F_fit = parse(Float64, split(last(filter(!isempty, readlines(joinpath(fit, "trace_$K.csv")))), ",")[3])

# data subsets as the multistart fit
pa_all = load_pa()
pa = (tc = pa_all.tc[[e in DATA for e in (9, 10)]], t0 = pa_all.t0[[e in DATA for e in (11, 12)]])
scsh = load_scsh()[[e in DATA for e in CSV.read(joinpath(data_dir, "scsh.csv"), DataFrame).experiment]]
has_pa, has_scsh = !isempty(pa.tc) || !isempty(pa.t0), !isempty(scsh)
log_likelihood_pa_scsh(x) = (has_pa ? PA_loglikelihood(x, pa) : zero(eltype(x))) + (has_scsh ? SCSH_loglikelihood(x, scsh) : zero(eltype(x)))

F_extra = -log_likelihood_pa_scsh(xi)
H_extra = ForwardDiff.hessian(x -> -log_likelihood_pa_scsh(x), xi)

has_sctl = COMB != "pa_scsh"
if has_sctl
    model = set_solver_config(apoptosis_model(); alg = Tsit5(), fallback_alg = AutoVern7(Rodas5P()), stiffness_check = 2e4,
                              saveat_mode = :saveat, kwargs = (; abstol = 1e-8, reltol = 1e-12, maxiters = 10^4),
                              fallback_kwargs = (; maxiters = 10^5))
    focei = FOCEI(; inner_grad_tol = 1e-10, multistart_n = 0, multistart_k = 0,
                  inner_optimizer = NewtonInner(; curvature = ExactHessianCurvature(), g_abstol = 1e-10,
                                                x_abstol = 1e-10, maxiters = 100, globalization = :trust_region))
    events = sort(CSV.read(joinpath(data_dir, "sctl_events.csv"), DataFrame), [:experiment, :cell])
    sctl = load_sctl()
    datamodel = data_model(model, sctl[[events.experiment[parse(Int, id[2:end])] in DATA for id in sctl.ID], :];
                           weighted = true)
    b = [parse.(Float64, split(l, ",")) for l in filter(!isempty, readlines(fit_file("random_effect_modes", "csv", "random_effect_modes.csv")))]
    length(b) == length(unique(datamodel.df.ID)) || error("b has $(length(b)) cells, data model $(length(unique(datamodel.df.ID)))")
    t_F = @elapsed F_sctl, _, b = focei_gradient(datamodel, focei, xi, b)    # modes refined by the exact inner solve
else
    F_sctl, t_F = 0.0, 0.0
end
F = F_sctl + F_extra
println("COMB $COMB start $K  DATA $DATA  FIXED $FIXED  free ", length(FREE), "  PA tc ", length(pa.tc), " t0 ",
        length(pa.t0), "  SCSH rows ", length(scsh), has_sctl ? "  SCTL cells $(length(b))" : "")
println("objective check: SCTL $F_sctl  PA and SCSH $F_extra  objective $F  fit $F_fit  difference $(F - F_fit)  ($(round(t_F; digits = 1)) s)"); flush(stdout)
write(joinpath(outdir, "objective_check.csv"), "combination,start,objective,objective_reference,difference,sctl_weighted,pa_scsh\n$COMB,$K,$F,$F_fit,$(F - F_fit),$F_sctl,$F_extra\n")
abs(F - F_fit) <= 1e-2 || error("objective at the estimate $F, fit $F_fit, |difference| > 1e-2")    # a wrong data subset gives O(1) and more
# FOCEI columns, one file per free entry j (35 values, the gradient difference quotient in all entries)
t0 = time()
col(j) = joinpath(outdir, "cols", "col_$j.csv")
for (n, j) in enumerate(FREE)
    has_sctl || break
    isfile(col(j)) && continue
    t = @elapsed begin
        e = zeros(35); e[j] = H_STEP
        c = (focei_gradient(datamodel, focei, xi .+ e, b)[2] .- focei_gradient(datamodel, focei, xi .- e, b)[2]) ./ (2H_STEP)
    end
    write(col(j) * ".tmp", join(c, "\n") * "\n"); mv(col(j) * ".tmp", col(j); force = true)
    println("column $j ($n of $(length(FREE))) $(round(t; digits = 1)) s"); flush(stdout)
end
has_sctl && !all(isfile ∘ col, FREE) && (println("columns incomplete, no H"); exit(0))

H_focei = has_sctl ? reduce(hcat, [parse.(Float64, filter(!isempty, readlines(col(j)))) for j in FREE])[FREE, :] :
                     zeros(length(FREE), length(FREE))
H = (H_focei .+ H_focei') ./ 2 .+ H_extra[FREE, FREE]
asym = has_sctl ? maximum(abs.(H_focei .- H_focei')) : 0.0
ev = eigvals(Symmetric(H))
open(io -> foreach(i -> println(io, join(H[i, :], ",")), axes(H, 1)), joinpath(outdir, "hessian_free.csv"), "w")
write(joinpath(outdir, "free.csv"), join(FREE, "\n") * "\n")
write(joinpath(outdir, "eigenvalues.csv"), join(ev, "\n") * "\n")
println("H over $(length(FREE)) free entries: max |H_FOCEI - H_FOCEI'| $asym, eigenvalues $(extrema(ev)), ",
        "below 1e-5: $(count(<(1e-5), ev)), negative: $(count(<(0), ev)), columns $(round(time() - t0; digits = 1)) s")
println("max RSS ", round(Sys.maxrss() / 2^30; digits = 2), " GiB")
