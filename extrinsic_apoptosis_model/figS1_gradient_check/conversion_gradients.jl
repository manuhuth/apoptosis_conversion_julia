# Figure S1, conversion reaction model (MixedEffectDataIntegration.ConversionReaction): gradients of the negative
# log-likelihoods of the three datasets at the weighted Gauss-Hermite optimum (start 114 of the weighted fit with 12
# Gauss-Hermite nodes, objective -68.160373, data/parameter_estimate_conversion.txt), settings of the conversion fit script:
#   SCTL  NoLimits FOCEI (first-order conditional estimation with interaction), weighted 1/N, Tsit5 with tolerances 1e-12
#   PA    means of x2 by Gauss-Hermite with 12 nodes per dimension
#   SCSH  variances of x2 by Gauss-Hermite with 12 nodes per dimension
# by forward and central finite differences (steps 1e-10 ... 1e-1) and ForwardDiff (the production code), against
# a reference from the closed-form solution x2(t) = k1/k + (k2 - k1)/k exp(-k t), k = k1 + k2.
#   julia -t 8 --project=../../MixedEffectDataIntegration conversion_gradients.jl results/conversion
# Reads data/parameter_estimate_conversion.txt, random_effect_modes_conversion.csv and the synthetic dataset of the conversion
# reaction model in data/conversion_synthetic_data/ (sctl.csv, sctl_events.csv, pa.csv, scsh.csv). Writes conversion_gradients.csv,
# conversion_fd.csv, conversion_timing.csv into <outdir>, which plot_figS1_gradient_check.py reads.
using MixedEffectDataIntegration.ConversionReaction
using MixedEffectDataIntegration.ConversionReaction: load_sctl, PA_loglikelihood,
                                                    SCSH_loglikelihood, x2_closed_form, lin_sigma_noise
using MixedEffectDataIntegration: gauss_hermite, normal_loglik
import NoLimits
using NoLimits: set_solver_config, get_params, FOCEI, NewtonInner, FisherInformationCurvature, AcceptedWarmStarts
using InteriorPointBFGS: IPBFGS
using OrdinaryDiffEq: Tsit5
using ComponentArrays: ComponentArray, getaxes
using SciMLBase: EnsembleThreads
using Random: Xoshiro
using ForwardDiff, CSV, DataFrames, Printf, Statistics
include(joinpath(@__DIR__, "sensitivity.jl"))    # seed_obs and focei_cell for the closed-form reference
const outdir = ARGS[1]; mkpath(outdir)
const data_in = joinpath(@__DIR__, "data")
const dataset = joinpath(data_in, "conversion_synthetic_data")
const xi0 = parse.(Float64, readlines(joinpath(data_in, "parameter_estimate_conversion.txt")))
const b0 = [parse.(Float64, split(l, ",")) for l in readlines(joinpath(data_in, "random_effect_modes_conversion.csv"))]
const steps = 10.0 .^ (-10:-1)
const re_beta = [1, 2, 4]    # positions of the random effects k1, k2, tau in log_xi
t_all = time()

# ---- SCTL: NoLimits FOCEI -----------------------------------------------------------------------------------
model = set_solver_config(conversion_model(); alg = Tsit5(), saveat_mode = :saveat,
                          kwargs = (; abstol = 1e-12, reltol = 1e-12))
datamodel = data_model(model; weighted = true, sctl = load_sctl(dataset))
axs = getaxes(get_params(datamodel; scale = :untransformed))
# production: inner solve of the run script (gradient tolerance 1e-4). tight: the same inner solve to |grad| 1e-11,
# so that every finite-difference evaluation is at its own mode.
focei(; tight) = FOCEI(; optimizer = IPBFGS(), optim_kwargs = (; maxiters = 0), precondition = false,
                       inner_grad_tol = tight ? 1e-11 : 1e-4, multistart_n = 0, multistart_k = 0,
                       inner_optimizer = NewtonInner(; curvature = FisherInformationCurvature(true),
                                                     x_abstol = tight ? 0.0 : 1e-10, g_abstol = tight ? 1e-11 : 1e-8,
                                                     maxiters = 1000, globalization = :trust_region),
                       warm_starts = AcceptedWarmStarts(; multistart_every = 10, initial_multistart = true,
                                                        refresh = false, seed = 0))
# NoLimits takes the natural parameters exp(theta) (all fixed effects have scale = :log), gradients are mapped back.
# Value and value + gradient at theta, inner solve warm-started at the modes eta (eta scale of NoLimits)
function evaluator(method)
    _, batches, constants = NoLimits._build_re_batch_infos(datamodel, NamedTuple())
    inner = NoLimits._resolve_inner_options(method.inner, datamodel)
    ll_cache = NoLimits.build_ll_cache(datamodel; ode_args = (), ode_kwargs = NamedTuple(),
                                       serialization = EnsembleThreads(), force_saveat = true)
    kw = (; inner, hessian = method.hessian, cache_opts = method.cache, rng = Xoshiro(1), hmode = NoLimits._FOCEIHess(true),
          multistart = NoLimits._resolve_multistart_options(method.multistart, inner))
    function cache(eta)
        c = NoLimits._init_laplace_eval_cache(length(batches), Float64)
        c.warm = [copy(eta[only(info.inds)]) for info in batches]
        c
    end
    objective(theta, eta) = NoLimits._laplace_objective_only(datamodel, batches, ComponentArray(exp.(theta), axs), constants,
                                                          ll_cache, cache(eta); kw...)
    function objective_gradient(theta, eta)
        F, g, modes = NoLimits._laplace_objective_and_grad(datamodel, batches, ComponentArray(exp.(theta), axs), constants,
                                                           ll_cache, cache(eta); kw...)
        eta_new = similar(eta)
        for (k, info) in enumerate(batches)
            eta_new[only(info.inds)] = collect(modes[k])
        end
        F, collect(g) .* exp.(theta), eta_new
    end
    (; value = objective, value_gradient = objective_gradient)
end
tight, production = evaluator(focei(; tight = true)), evaluator(focei(; tight = false))

# ---- SCTL reference: closed-form x2, event time by Newton (values) and the Taylor step (duals), FOCEI formula
# of focei_cell with the exact Hessian in the implicit function theorem
const sctl = load_sctl(dataset)
const cells = map(unique(sctl.ID)) do id
    r = sctl[sctl.ID .== id, :]
    m, e = .!ismissing.(r.y), findfirst(!ismissing, r.z)
    (; ts = Float64.(r.t[m]), y = Float64.(r.y[m]), z = Float64(r.z[e]), t_end = Float64(r.t[e]), w = r.w[1])
end
const xv_conv = [1, 2, 3 + 3, 3]               # x = (log k1, log k2, log s, log tau) in v = (eta (3), xi (7))
x_conv(eta, xi) = [eta[1], eta[2], xi[3], eta[3]]
prior_conv(v) = (eta = v[1:3]; xi = v[4:10];
                 sum(-0.5 * (eta[a] - xi[re_beta[a]])^2 * exp(-xi[4+a]) - 0.5 * xi[4+a] - 0.5 * log(2pi) for a in 1:3))
precision_conv(xi) = [exp(-xi[4+a]) for a in 1:3]
x2dot_closed(t, lin) = (k = lin[1] + lin[2]; -(lin[2] - lin[1]) * exp(-k * t))
function exact_cell(cell, eta, xi)
    x = x_conv(eta, xi)
    lin = exp.(seed_obs(x, [1, 2, 4], Val(4), Val(3)))
    linv = exp.(x)
    g(t, l) = l[3] * x2_closed_form(l[1], l[2], t) - l[1] / (l[1] + l[2]) * l[4]
    gd(t, l) = l[3] * x2dot_closed(t, l)
    x2 = [x2_closed_form(lin[1], lin[2], t) for t in cell.ts]
    if g(0.0, linv) < 0 && g(cell.t_end, linv) > 0      # x2 increases at this point, crossing upwards
        s = cell.t_end / 2
        for _ in 1:100
            s -= g(s, linv) / gd(s, linv)
        end
        g2 = linv[3] * (linv[1] + linv[2]) * (linv[2] - linv[1]) * exp(-(linv[1] + linv[2]) * s)
        g0, g1 = g(s, lin), gd(s, lin)
        tc, r = s - g0 / g1 - g2 * g0^2 / (2 * g1^3), zero(g0)
    else
        tc, r = zero(lin[1]) + cell.t_end, g(cell.t_end, lin)
    end
    mu = vcat(lin[3] .* x2, [tc, r])
    focei_cell(mu, vcat(cell.y, cell.z, 0.0), fill(0.06, length(mu)), xv_conv, 3, 7, prior_conv, precision_conv,
               vcat(eta, xi), cell.w)
end
# Newton on eta with the exact Hessian, to |grad| 1e-11 or the rounding floor after 20 steps
function cell_mode(cell, eta, xi)
    eta = copy(eta)
    for it in 0:20
        res = exact_cell(cell, eta, xi)
        g = maximum(abs, res.g_eta)
        (g <= 1e-11 || it == 20) && return (; res..., eta, g)
        eta .-= res.H_eta \ res.g_eta
    end
end

eta_warm = [b .+ xi0[re_beta] for b in b0]
F_nl, g_nl, eta_nl = tight.value_gradient(xi0, eta_warm)
res = [cell_mode(cells[i], eta_nl[i], xi0) for i in eachindex(cells)]
F_ref, g_ref = sum(r.F for r in res), sum(r.grad for r in res)
@printf("SCTL F NoLimits %.12f  F closed form %.12f  max |eta_NoLimits - eta_closed| %.1e  max |grad eta| closed form %.1e\n",
        F_nl, F_ref, maximum(maximum(abs.(eta_nl[i] .- res[i].eta)) for i in eachindex(cells)), maximum(r.g for r in res))

fd_rows = NamedTuple[]
F0 = tight.value(xi0, eta_nl)
for h in steps, k in 1:7
    e = h .* (1:7 .== k)
    tp = @elapsed Fp = tight.value(xi0 .+ e, eta_nl)
    tm = @elapsed Fm = tight.value(xi0 .- e, eta_nl)
    push!(fd_rows, (data = "SCTL", entry = k, h, F0, F_plus = Fp, F_minus = Fm, time_plus = tp, time_minus = tm))
end

# ---- PA and SCSH (Gauss-Hermite 12) -------------------------------------------------------------------------
# The likelihood standard deviations are the noise of the moment alone (column sigma_m for PA, 0.001 for SCSH),
# without the sampling standard errors se_m and se_C.
const pa_table, scsh_table = CSV.read(joinpath(dataset, "pa.csv"), DataFrame), CSV.read(joinpath(dataset, "scsh.csv"), DataFrame)
pa = (ts = Vector{Float64}(pa_table.time), y = Vector{Float64}(pa_table.m), sigma = Vector{Float64}(pa_table.sigma_m))
scsh = (ts = Vector{Float64}(scsh_table.time), C = Vector{Float64}(scsh_table.C), sigma = fill(0.001, nrow(scsh_table)),
        noise_sd = lin_sigma_noise)
pa_F(xi) = -PA_loglikelihood(xi, pa; means = :gauss_hermite, nodes = 12)
scsh_F(xi) = -SCSH_loglikelihood(xi, scsh; means = :gauss_hermite, nodes = 12)
# reference: the same rule on the closed form of x2
function closed_form_moments(xi, ts, n = 12)
    z, w = gauss_hermite(n)
    sd = exp.(0.5 .* xi[5:6])
    m, M2 = zeros(eltype(xi), length(ts)), zeros(eltype(xi), length(ts))
    for i in 1:n, j in 1:n
        x2 = x2_closed_form.(exp(xi[1] + sd[1] * z[i]), exp(xi[2] + sd[2] * z[j]), ts)
        m .+= w[i] * w[j] .* x2
        M2 .+= w[i] * w[j] .* x2 .^ 2
    end
    m, M2 .- m .^ 2
end
pa_closed(xi) = -normal_loglik(closed_form_moments(xi, pa.ts)[1], pa.y, pa.sigma)
scsh_closed(xi) = -normal_loglik(closed_form_moments(xi, scsh.ts)[2] .+ lin_sigma_noise^2, scsh.C, scsh.sigma)

for (name, Fv) in (("PA", pa_F), ("SCSH", scsh_F)), h in steps, k in 1:7
    e = h .* (1:7 .== k)
    tp = @elapsed Fp = Fv(xi0 .+ e)
    tm = @elapsed Fm = Fv(xi0 .- e)
    push!(fd_rows, (data = name, entry = k, h, F0 = Fv(xi0), F_plus = Fp, F_minus = Fm, time_plus = tp, time_minus = tm))
end
CSV.write(joinpath(outdir, "conversion_fd.csv"), DataFrame(fd_rows))

grads = DataFrame(data = "SCTL", entry = 1:7, reference = g_ref, forwarddiff = g_nl)
for (name, Fv, Fc) in (("PA", pa_F, pa_closed), ("SCSH", scsh_F, scsh_closed))
    @printf("%s F %.12f  F closed form %.12f\n", name, Fv(xi0), Fc(xi0))
    append!(grads, DataFrame(data = name, entry = 1:7, reference = ForwardDiff.gradient(Fc, xi0),
                             forwarddiff = ForwardDiff.gradient(Fv, xi0)))
end
CSV.write(joinpath(outdir, "conversion_gradients.csv"), grads)

# ---- timings: warm, median of 5, same threads ------------------------------------------------------------------
# finite differences with step 1e-4: forward 1 + 7, central 14 evaluations. SCTL with the production inner solve
# warm-started at the modes at xi0, as in a fit, ForwardDiff with value.
med(f) = (f(); median([@elapsed(f()) for _ in 1:5]))
shift(k, s) = xi0 .+ s * 1e-4 .* (1:7 .== k)
fwd(Fv) = () -> (Fv(xi0); for k in 1:7; Fv(shift(k, 1)); end)
ctr(Fv) = () -> (for k in 1:7; Fv(shift(k, 1)); Fv(shift(k, -1)); end)
sctl_F(xi) = production.value(xi, eta_nl)
timing = DataFrame(data = String[], method = String[], seconds = Float64[])
for (name, Fv, ad) in (("SCTL", sctl_F, () -> production.value_gradient(xi0, eta_nl)),
                       ("PA", pa_F, () -> ForwardDiff.gradient(pa_F, xi0)),
                       ("SCSH", scsh_F, () -> ForwardDiff.gradient(scsh_F, xi0)))
    for (m, f) in (("finite_forward", fwd(Fv)), ("finite_central", ctr(Fv)), ("forwarddiff", ad))
        push!(timing, (name, m, med(f)))
        @printf("time %s %s %.5f s\n", name, m, timing.seconds[end])
    end
end
timing.threads .= Threads.nthreads()
CSV.write(joinpath(outdir, "conversion_timing.csv"), timing)
@printf("done %.0f s\n", time() - t_all)
