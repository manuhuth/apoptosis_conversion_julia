# PA and SCSH datasets of the apoptosis model (9, 10 PA time courses, 11, 12 PA t = 0, 13, 14 SCSH) at the check
# point: negative log-likelihood gradients by finite differences (steps 1e-10 ... 1e-1), ForwardDiff (the production
# code, MixedEffectDataIntegration.ExtrinsicApoptosis) and forward sensitivities (sens_apoptosis.jl), the reference, and warm timings.
#   julia -t 8 --project=../../MixedEffectDataIntegration pa_scsh_apoptosis.jl <gauss_hermite|sigma_points> <outdir> <dataset ...>
# Reads data/theta_apoptosis_check_point.txt. Writes <outdir>/pa_scsh_methods_<means>_d<d>.csv, fd_pa_scsh_<means>_d<d>.csv and
# pa_scsh_summary_<means>_<datasets>.csv.
# Reference: PA time courses by ForwardDiff through a copy of EA.PA_tc_means with tight ODE settings (Vern9, abstol
# 1e-20, reltol 1e-13), checked against forward sensitivities at the same settings and against Richardson-
# extrapolated central differences. PA t = 0 and SCSH have closed forms, ForwardDiff is exact there.
include(joinpath(@__DIR__, "setup_apoptosis.jl"))
include(joinpath(@__DIR__, "sens_apoptosis.jl"))
means, outdir = Symbol(ARGS[1]), ARGS[2]
datasets = parse.(Int, ARGS[3:end])
mkpath(outdir)
t_start = time()
theta0 = read_vector(theta_file)
pa = EA.load_pa()
scsh_table = CSV.read(joinpath(EA.data_dir, "scsh.csv"), DataFrame)
scsh = EA.load_scsh()
nodes = 6

# Negative log-likelihood of one dataset at theta (production code)
function F_dataset(theta, d; tc_means = EA.PA_tc_means)
    xi = EA.from_optimizer_parameters(theta)
    if d in (9, 10)
        e = pa.tc[d-8]
        Y = tc_means(xi, e; means, nodes)
        Y === nothing && return oftype(xi[1], Inf)
        -EA.normal_loglik(Y, e.y, e.sigma)
    elseif d in (11, 12)
        e = pa.t0[d-10]
        -EA.normal_loglik(EA.PA_t0_means(xi, e; means), e.y, e.sigma)
    else
        -EA.SCSH_loglikelihood(xi, scsh[scsh_table.experiment .== d])
    end
end

# Copy of EA.PA_tc_means with the solver as an argument (reference only)
function tc_means_tight(log_xi, experiment; means, nodes)
    log_beta, log_D = view(log_xi, 1:24), view(log_xi, 25:35)
    pts = EA.pa_points(log_D, EA.idx_b_CD95, means, nodes)
    contributions = Vector{Any}(undef, length(pts))
    Threads.@threads :greedy for j in eachindex(pts)
        b, w = pts[j]
        lin_p = EA.make_lin_p(log_beta, b, EA.idx_p_CD95)
        prob = ODEProblem(EA.ode_model!, EA.make_u0(lin_p, experiment.L), (0.0, experiment.ts[end]), lin_p)
        sol = solve(prob, Vern9(); saveat = experiment.ts, save_idxs = 4:11, abstol = 1e-20, reltol = 1e-13, maxiters = 10^7)
        contributions[j] = [w * lin_p[18] .* [u[1] + u[2], u[4], u[3], u[5] + u[6], u[7], u[8]] for u in sol.u]
    end
    Y = permutedims(reduce(hcat, sum(contributions)))
    hcat(Y[:, 1:4] ./ sum(Y[1, 1:4]), Y[:, 5:6] ./ sum(Y[1, 5:6]))
end

sens_tight = (; alg = Vern9(), kwargs = (; abstol = 1e-20, reltol = 1e-13, maxiters = 10^7))
function sens_dataset(theta, d; ode = (; alg = Tsit5(), kwargs = (; abstol = 1e-16, reltol = 1e-8, maxiters = 10^4)))
    if d in (13, 14)
        F, G = sens_scsh(theta, scsh, scsh_table.experiment .- 12)
        return F[d-12], G[d-12]
    end
    xi = EA.from_optimizer_parameters(theta)
    if d in (9, 10)
        e = pa.tc[d-8]
        ll = EA.normal_loglik(sens_pa_tc_means(xi, e; means, nodes, ode), e.y, e.sigma)
    else
        e = pa.t0[d-10]
        ll = EA.normal_loglik(EA.PA_t0_means(seed_xi(xi), e; means), e.y, e.sigma)
    end
    g = collect(partials(ll))
    @assert g[22] == 0
    -value(ll), -g
end

steps = 10.0 .^ (-10:-1)
summary = DataFrame(dataset = Int[], means = String[], F = Float64[], time_finite_forward = Float64[],
                    time_finite_central = Float64[], time_forwarddiff = Float64[], time_sensitivity = Float64[],
                    threads = Int[])
for d in datasets
    F0 = F_dataset(theta0, d)
    g_ad = ForwardDiff.gradient(th -> F_dataset(th, d), theta0)
    F_s, g_s = sens_dataset(theta0, d)
    if d in (9, 10)
        g_ref = ForwardDiff.gradient(th -> F_dataset(th, d; tc_means = tc_means_tight), theta0)
        _, g_ref_sens = sens_dataset(theta0, d; ode = sens_tight)
        Fr(th) = F_dataset(th, d; tc_means = tc_means_tight)
        central(h) = [(Fr(theta0 .+ h .* (1:35 .== k)) - Fr(theta0 .- h .* (1:35 .== k))) / 2h for k in 1:35]
        g_rich = (4 .* central(5e-4) .- central(1e-3)) ./ 3
    else
        g_ref, g_ref_sens, g_rich = g_ad, g_s, fill(NaN, 35)
    end
    @printf("dataset %d %s  F %.10f  F_sens - F %.1e  rel(ad, ref) %.1e  rel(sens, ref) %.1e  rel(sens tight, ref) %.1e  rel(Richardson, ref) %.1e  %.0f s\n",
            d, means, F0, F_s - F0, norm(g_ad - g_ref) / norm(g_ref), norm(g_s - g_ref) / norm(g_ref),
            norm(g_ref_sens - g_ref) / norm(g_ref), norm(g_rich - g_ref) / norm(g_ref), time() - t_start)
    CSV.write(joinpath(outdir, "pa_scsh_methods_$(means)_d$d.csv"),
              DataFrame(entry = 1:35, reference = g_ref, reference_sensitivity = g_ref_sens, richardson = g_rich,
                        forwarddiff = g_ad, sensitivity = g_s))
    rows = NamedTuple[]
    for h in steps, k in 1:35
        tp = @elapsed Fp = F_dataset(theta0 .+ h .* (1:35 .== k), d)
        tm = @elapsed Fm = F_dataset(theta0 .- h .* (1:35 .== k), d)
        push!(rows, (entry = k, h, F0, F_plus = Fp, F_minus = Fm, time_plus = tp, time_minus = tm))
    end
    CSV.write(joinpath(outdir, "fd_pa_scsh_$(means)_d$d.csv"), DataFrame(rows))
    med(f) = (f(); median([@elapsed(f()) for _ in 1:5]))
    fwd() = (F_dataset(theta0, d); for k in 1:35; F_dataset(theta0 .+ 1e-4 .* (1:35 .== k), d); end)
    ctr() = (for k in 1:35; F_dataset(theta0 .+ 1e-4 .* (1:35 .== k), d); F_dataset(theta0 .- 1e-4 .* (1:35 .== k), d); end)
    push!(summary, (d, string(means), F0, med(fwd), med(ctr), med(() -> (F_dataset(theta0, d); ForwardDiff.gradient(th -> F_dataset(th, d), theta0))),
                    med(() -> sens_dataset(theta0, d)), Threads.nthreads()))
    @printf("  times: forward %.4f, central %.4f, ForwardDiff %.4f, sensitivities %.4f s  %.0f s\n", summary[end, 4],
            summary[end, 5], summary[end, 6], summary[end, 7], time() - t_start)
end
CSV.write(joinpath(outdir, "pa_scsh_summary_$(means)_$(join(datasets, "_")).csv"), summary)
