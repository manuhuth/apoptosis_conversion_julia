# Finite differences of the FOCEI objective of SCTL experiment e (apoptosis) at the check point.
#   julia -t 8 --project=../../MixedEffectDataIntegration fd_sctl_apoptosis.jl <e> <tight 0/1> <outdir> <h1> [h2 ...]
# Reads data/theta_apoptosis_check_point.txt and data/eta_apoptosis.csv. Writes <outdir>/fd_sctl_e<e>_tight<0/1>_h<h>.csv
# (read by plot_figS1_gradient_check.py), all 35 entries per step.
# Every evaluation F(theta +- h e_k) is the NoLimits FOCEI value at the modes of theta +- h e_k. The modes are
# found by exact Newton steps (second-order sensitivities, sens_apoptosis.jl) to |grad| 1e-10, warm-started at the
# modes at theta. The NoLimits inner solve then accepts them unchanged (gradient tolerance 1e-4). tight = 1 uses
# the reference ODE settings (Vern9, abstol 1e-14, reltol 1e-13) for both.
include(joinpath(@__DIR__, "setup_apoptosis.jl"))
include(joinpath(@__DIR__, "sens_apoptosis.jl"))
e, tight, outdir = parse(Int, ARGS[1]), ARGS[2] == "1", ARGS[3]
steps = parse.(Float64, ARGS[4:end])
mkpath(outdir)
t_start = time()
S = apoptosis_setup(; tight)
theta = ComponentArray(read_vector(theta_file), S.axs)
idx = findall(==(e), cell_experiment)
eta0 = read_modes(joinpath(script_dir, "data", "eta_apoptosis.csv"))[idx]
cells = sctl_cells()[idx]
ode = tight ? (; alg = Vern9(), kwargs = (; abstol = 1e-14, reltol = 1e-13, maxiters = 10^5)) :
              (; alg = Tsit5(), kwargs = (; abstol = 1e-8, reltol = 1e-12, maxiters = 10^4))
ev = SCTLEvaluator(S.experiments[e], focei_method(S.method.lb, S.method.ub; tight = false))
# A cell whose Newton solve fails (at the largest steps) keeps its warm start, NoLimits then solves it to 1e-4.
function modes_at(th)
    out = Vector{Vector{Float64}}(undef, length(cells))
    Threads.@threads :greedy for i in eachindex(cells)
        out[i] = try
            r = sens_cell_mode(cells[i], eta0[i], collect(th); ode)
            r.g > 1e-6 && @printf("cell %d: max |grad eta| %.1e at a shifted theta\n", i, r.g)
            r.eta
        catch err
            @printf("cell %d: Newton solve failed (%s), warm start kept\n", i, typeof(err))
            eta0[i]
        end
    end
    out
end
eta = modes_at(theta)
F0 = sctl_value(ev, theta, eta)
t0 = @elapsed sctl_value(ev, theta, modes_at(theta))
@printf("experiment %d tight %d F0 %.12f (%.2f s)  setup %.0f s\n", e, tight, F0, t0, time() - t_start)
for h in steps
    file = joinpath(outdir, "fd_sctl_e$(e)_tight$(Int(tight))_h$(h).csv")
    open(file, "w") do io
        println(io, "entry,h,F0,F_plus,F_minus,time_base,time_plus,time_minus")
        for k in 1:35
            tp = copy(theta); tp[k] += h
            tm = copy(theta); tm[k] -= h
            time_plus = @elapsed Fp = sctl_value(ev, tp, modes_at(tp))
            time_minus = @elapsed Fm = sctl_value(ev, tm, modes_at(tm))
            @printf(io, "%d,%.17g,%.17g,%.17g,%.17g,%.6g,%.6g,%.6g\n", k, h, F0, Fp, Fm, t0, time_plus, time_minus)
            flush(io)
        end
    end
    @printf("h %.0e done  %.0f s\n", h, time() - t_start)
end
