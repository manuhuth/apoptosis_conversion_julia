# SCTL experiment e of the apoptosis model at the check point: FOCEI value and gradient by ForwardDiff (NoLimits,
# the production code) and by forward sensitivities (sens_apoptosis.jl), with warm timings (median of 5).
#   julia -t 8 --project=../../MixedEffectDataIntegration sctl_methods_apoptosis.jl <e> <tight 0/1> <outdir> [sens_only]
# Reads data/theta_apoptosis_check_point.txt and data/eta_apoptosis.csv. Writes <outdir>/sctl_methods_e<e>_tight<0/1>.csv,
# eta_e<e>_tight<0/1>.csv and (tight 0) sctl_summary_e<e>_tight0.csv.
# sens_only: forward sensitivities only (the NoLimits solve at the tight settings is too slow for experiments 2, 4, 7, 8),
# the ForwardDiff column is then NaN.
# tight = 0: production ODE settings (Tsit5, abstol 1e-8, reltol 1e-12), tight = 1: reference settings (Vern9,
# abstol 1e-14, reltol 1e-13), for both methods. Modes: data/eta_apoptosis.csv, refined to |grad| 1e-10 by
# exact Newton steps under these settings (sens_sctl), the NoLimits gradient is evaluated at the same modes.
include(joinpath(@__DIR__, "setup_apoptosis.jl"))
include(joinpath(@__DIR__, "sens_apoptosis.jl"))
e, tight, outdir = parse(Int, ARGS[1]), ARGS[2] == "1", ARGS[3]
mkpath(outdir)
t_start = time()
S = apoptosis_setup(; tight)
theta = ComponentArray(read_vector(theta_file), S.axs)
idx = findall(==(e), cell_experiment)
eta0 = read_modes(joinpath(script_dir, "data", "eta_apoptosis.csv"))[idx]
sens_ode = tight ? (; alg = Vern9(), kwargs = (; abstol = 1e-14, reltol = 1e-13, maxiters = 10^5)) :
                   (; alg = Tsit5(), kwargs = (; abstol = 1e-8, reltol = 1e-12, maxiters = 10^4))
cells = sctl_cells()[idx]
F_s, g_s, eta, its, gmax = sens_sctl(cells, eta0, collect(theta); ode = sens_ode)
@printf("experiment %d tight %d  F_sens %.12f  Newton steps %s  max |grad eta| %.1e  max |eta - eta0| %.2e  %.0f s\n", e, tight, F_s,
        string(extrema(its)), gmax, maximum(maximum(abs.(eta[i] .- eta0[i])) for i in eachindex(eta)), time() - t_start)
sens_only = length(ARGS) >= 4 && ARGS[4] == "sens_only"
ev_prod = SCTLEvaluator(S.experiments[e], focei_method(S.method.lb, S.method.ub; tight = false))
F_nl, g_nl = sens_only ? (NaN, fill(NaN, 35)) : sctl_value_gradient(ev_prod, theta, eta)
@printf("F_NoLimits %.12f  diff %.2e  %.0f s\n", F_nl, F_s - F_nl, time() - t_start)
rel = norm(g_s .- g_nl) / norm(g_nl)
@printf("gradient rel. difference (2-norm) %.2e, max entrywise %.2e  %.0f s\n", rel,
        maximum(abs.(g_s .- g_nl)) / maximum(abs.(g_nl)), time() - t_start)
tag = "e$(e)_tight$(Int(tight))"
CSV.write(joinpath(outdir, "sctl_methods_$tag.csv"), DataFrame(entry = 1:35, forwarddiff = g_nl, sensitivity = g_s))
write(joinpath(outdir, "eta_$tag.csv"), join((join(v, ",") for v in eta), "\n") * "\n")
tight && exit()
# warm timings at the production settings, median of 5 (production inner settings for ForwardDiff, as in the fit)
t_fd = median([@elapsed(sctl_value_gradient(ev_prod, theta, eta)) for _ in 1:5])
t_se = median([@elapsed(sens_sctl(cells, eta, collect(theta); ode = sens_ode)) for _ in 1:5])
t_val = median([@elapsed(sctl_value(ev_prod, theta, eta)) for _ in 1:5])
@printf("time: value %.3f s, ForwardDiff %.3f s, sensitivities %.3f s (threads %d)  total %.0f s\n", t_val, t_fd, t_se,
        Threads.nthreads(), time() - t_start)
CSV.write(joinpath(outdir, "sctl_summary_$tag.csv"),
          DataFrame(experiment = e, tight = Int(tight), F_forwarddiff = F_nl, F_sensitivity = F_s, time_value = t_val,
                    time_forwarddiff = t_fd, time_sensitivity = t_se, threads = Threads.nthreads()))
