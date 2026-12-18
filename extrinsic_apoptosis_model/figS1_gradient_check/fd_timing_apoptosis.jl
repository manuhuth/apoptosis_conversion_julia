# Warm time of the forward (36 evaluations) and central (70 evaluations) finite-difference gradient of the FOCEI
# objective of SCTL experiment e, step 1e-4, with the production inner solve (Gauss-Newton trust region, gradient
# tolerance 1e-4, warm start at the modes at theta), as a fit would compute it. Median of 3 (or of the given number
# of repeats, 1 for experiment 8, whose repeats are slow).
#   julia -t 8 --project=../../MixedEffectDataIntegration fd_timing_apoptosis.jl <e> <outdir> [repeats]
# Reads data/theta_apoptosis_check_point.txt and data/eta_apoptosis.csv. Writes <outdir>/fd_timing_e<e>.csv.
include(joinpath(@__DIR__, "setup_apoptosis.jl"))
e, outdir = parse(Int, ARGS[1]), ARGS[2]
repeats = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 3
mkpath(outdir)
t_start = time()
S = apoptosis_setup()
theta = ComponentArray(read_vector(theta_file), S.axs)
eta = read_modes(joinpath(script_dir, "data", "eta_apoptosis.csv"))[findall(==(e), cell_experiment)]
ev = SCTLEvaluator(S.experiments[e], focei_method(S.method.lb, S.method.ub; tight = false))
h = 1e-4
shifted(k, s) = (t = copy(theta); t[k] += s * h; t)
forward() = (sctl_value(ev, theta, eta); for k in 1:35; sctl_value(ev, shifted(k, 1), eta); end)
central() = (for k in 1:35; sctl_value(ev, shifted(k, 1), eta); sctl_value(ev, shifted(k, -1), eta); end)
forward()
t_fw = median([@elapsed(forward()) for _ in 1:repeats])
t_ce = median([@elapsed(central()) for _ in 1:repeats])
@printf("experiment %d  forward %.3f s  central %.3f s  (threads %d)  %.0f s\n", e, t_fw, t_ce, Threads.nthreads(), time() - t_start)
CSV.write(joinpath(outdir, "fd_timing_e$e.csv"),
          DataFrame(experiment = e, time_finite_forward = t_fw, time_finite_central = t_ce, repeats = repeats,
                    threads = Threads.nthreads()))
