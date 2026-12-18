# Synthetic datasets of the extrinsic apoptosis model (simulation study) at known parameters log_xi, in the
# design of the real data (data/ExtrinsicApoptosis): the same experiments, cell numbers, ligand doses, stamp patterns,
# PA times and sigmas, SCSH standard errors. Three data types, each on its own RNG stream derived from the seed
# (apoptosis_stream), so a type does not depend on the draws of the others.
#   SCTL: per cell 8 random effects b ~ N(0, D) (variances of the cell line, idx_b), lin_p = make_lin_p. Death time tc =
#         first crossing of tBID over alpha_i BID0_i (model.jl), observed as z = tc + N(0, 5). Stamps of the cell: those
#         of the real cell with the same index in the same experiment (8 stamps, the last at the observed death time z
#         as in the real data), scaled by z / z_real. Measurements kpr p18(t) + N(0, 1e-3), kpr p43(t) + N(0, 5e-3),
#         s_G PrF_ER(t) + N(0, 3), s_C PrF_NES(t) + N(0, 5), volume V_i + N(0, 300) at the first stamp. A measurand
#         missing in the real cell at a stamp is missing here. Draws per cell in this order: b (8, again if the cell
#         does not die), event noise, volume noise, 4 noises per stamp (also for missing values, so the stream does not depend on them).
#   PA:   the model mean of the likelihood (PA_tc_means, PA_t0_means, Gauss-Hermite with 6 nodes) + N(0, sigma) per
#         entry, sigma of pa.csv as given.
#   SCSH: the variances D_X + D_V of the likelihood + N(0, se) per entry, se of scsh.csv.
# A cell without crossing before t_max = 3000 min gets new random effects (the real data contain only dying cells), the
# number of such draws is truth.n_no_event.

# Truth of the study: the weighted optimum of the multistart with all data (start 334 of the 600 start points), log_xi
# (entry 22 = logit(alpha / lin_alpha_max)).
const log_xi_true = [
    6.968380433343421, 4.807427160919359, -5.702680202901772, -11.503873436896923, -8.798011156460092,
    -4.369409331911213, -6.169985149295142, -4.704423032796639, -2.240066866915171, -7.109976470365371,
    -5.09014862168636, 4.691098962303283, 2.3061605893705064, 4.464451432082757, 4.661386032198203,
    5.35649195384282, 8.481342100986824, 8.131643458824387, 7.2751874837658175, 7.488883667212359,
    8.23148771327016, -2.2975738905010648, -5.553561120854593, -3.966304643427998, -1.3239857833137798,
    -1.458600894675707, -2.0725429106413245, -1.9928891436254026, -2.090736254948007, -3.1271380664393487,
    -2.6521640108995994, -1.9874113509897655, -3.3023498060155516, -3.431833263835615, -2.103909811279799]

const sctl_sd = (p18 = 1e-3, p43 = 5e-3, ER = 3.0, NES = 5.0, V = 300.0, z = 5.0)    # model.jl
const t_max = 3000.0    # minutes, the real death times are below 600

# RNG of one data type of dataset `seed`: Xoshiro(seed xor constant of the type).
const stream_constants = (sctl = 0x7a3f1c5d9b2e4681, pa = 0x5c5b5d4e9f3a1b27, scsh = 0x2d9e6f84a1c3b755)
apoptosis_stream(seed, type) = Xoshiro(UInt64(seed) ⊻ stream_constants[type])

# Death time of the cell (first upward crossing of tBID over thr, t_max if none, NaN-free) with dense solver
# Tsit5 (SCTL tolerances of the fit), Rodas5P fallback. Returns (tc, crossed).
function death_time(lin_p, L)
    thr = lin_p[19] * lin_p[15]
    f = ODEFunction{true, SciMLBase.FullSpecialize}(ode_model!; jac = ode_jac!)
    prob = ODEProblem{true, SciMLBase.FullSpecialize}(f, make_u0(lin_p, L), (0.0, t_max), lin_p)
    callback = ContinuousCallback((u, t, integrator) -> u[11] - thr, SciMLBase.terminate!, nothing)
    kwargs = (; callback, save_everystep = false, save_start = false, abstol = 1e-8, reltol = 1e-12, maxiters = 10^6,
              verbose = OrdinaryDiffEq.SciMLLogging.None())
    sol = solve(prob, Tsit5(); kwargs...)
    SciMLBase.successful_retcode(sol) || (sol = solve(prob, AutoVern7(Rodas5P()); kwargs...))
    SciMLBase.successful_retcode(sol) || error("death time: ODE solve failed")
    sol.t[end] < t_max ? (sol.t[end], true) : (t_max, false)
end

# Observables (p18, p43, PrF_ER, PrF_NES) at the times ts, 4 x n_ts, without noise.
function sctl_means(lin_p, L, ts)
    f = ODEFunction{true, SciMLBase.FullSpecialize}(ode_model!; jac = ode_jac!)
    prob = ODEProblem{true, SciMLBase.FullSpecialize}(f, make_u0(lin_p, L), (0.0, maximum(ts)), lin_p)
    kwargs = (; saveat = ts, abstol = 1e-8, reltol = 1e-12, maxiters = 10^6, verbose = OrdinaryDiffEq.SciMLLogging.None())
    sol = solve(prob, Tsit5(); kwargs...)
    SciMLBase.successful_retcode(sol) || (sol = solve(prob, AutoVern7(Rodas5P()); kwargs...))
    SciMLBase.successful_retcode(sol) && length(sol.u) == length(ts) || error("SCTL means: ODE solve failed")
    [(lin_p[11] * u[8], lin_p[11] * u[7], lin_p[20] * u[12], lin_p[21] * u[14])[m] for m in 1:4, u in sol.u]
end

const sctl_measurands = ("p18", "p43", "PrERF1", "PrNESF2")

# SCTL tables (sctl.csv, sctl_events.csv) from the design of the real data, and the truth of the cells.
function simulate_sctl(log_xi, rng, design_dir)
    measurements = CSV.read(joinpath(design_dir, "sctl.csv"), DataFrame)
    events = sort(CSV.read(joinpath(design_dir, "sctl_events.csv"), DataFrame), [:experiment, :cell])
    log_beta, sd_D = view(log_xi, 1:24), exp.(0.5 .* view(log_xi, 25:35))
    sctl = DataFrame(experiment = Int[], cell_line = String[], condition_CD95L = Float64[], cell = Int[],
                     time = Float64[], measurand = String[], value = Float64[])
    out = DataFrame(experiment = Int[], cell_line = String[], condition_CD95L = Float64[], cell = Int[],
                    event_time = Float64[], sigma_data = Float64[])
    means, tcs, bs, n_no_event = Float64[], Float64[], Vector{Float64}[], 0
    for event in eachrow(events)
        real = measurements[(measurements.experiment .== event.experiment) .& (measurements.cell .== event.cell), :]
        stamps = sort(unique(real.time[real.measurand .!= "Volume"]))
        CD95 = event.cell_line == "CD95-HeLa"
        idx_p, idx_b = CD95 ? (idx_p_CD95, idx_b_CD95) : (idx_p_wt, idx_b_wt)
        local b, lin_p, tc
        while true    # redraw b of a cell that does not die before t_max (the real data contain only dying cells)
            b = sd_D[idx_b] .* randn(rng, 8)
            lin_p = make_lin_p(log_beta, b, idx_p)
            tc, crossed = death_time(lin_p, event.condition_CD95L)
            crossed && break
            n_no_event += 1
        end
        z_noise, V_noise, y_noise = sctl_sd.z * randn(rng), sctl_sd.V * randn(rng), randn(rng, 4, length(stamps))
        z = tc + z_noise
        ts = stamps .* (z / event.event_time)
        mu = sctl_means(lin_p, event.condition_CD95L, ts)
        sd = (sctl_sd.p18, sctl_sd.p43, sctl_sd.ER, sctl_sd.NES)
        row(time, measurand, value) = push!(sctl, (event.experiment, event.cell_line, event.condition_CD95L, event.cell,
                                                   time, measurand, value))
        present = Set(zip(real.measurand, real.time))
        for (k, t) in enumerate(ts), (m, measurand) in enumerate(sctl_measurands)
            (measurand, stamps[k]) in present || continue
            row(t, measurand, mu[m, k] + sd[m] * y_noise[m, k])
            push!(means, mu[m, k])
        end
        row(ts[1], "Volume", lin_p[18] + V_noise); push!(means, lin_p[18])
        push!(out, (event.experiment, event.cell_line, event.condition_CD95L, event.cell, z, sctl_sd.z))
        push!(tcs, tc); push!(bs, b)
    end
    (sctl = sctl, events = out, truth = (mean = means, tc = tcs, b = bs, n_no_event = n_no_event))
end

# PA table (pa.csv): the rows of the real table with value = model mean + N(0, sigma), the model means
# of PA_loglikelihood (Gauss-Hermite with `nodes` nodes), draws in the row order.
function simulate_pa(log_xi, rng, design_file; nodes = 6)
    table = CSV.read(design_file, DataFrame)
    pa = load_pa(design_file)
    mu = zeros(nrow(table))
    for (experiment, e) in zip(pa.tc, (9, 10))
        rows = findall(==(e), table.experiment)
        mu[rows] = vec(permutedims(PA_tc_means(log_xi, experiment; means = :gauss_hermite, nodes)))
    end
    for (experiment, e) in zip(pa.t0, (11, 12))
        rows = findall(==(e), table.experiment)
        mean_t0 = PA_t0_means(log_xi, experiment; means = :gauss_hermite)
        mu[rows] = [mean_t0[findfirst(==(m), pa_t0_measurands)] for m in table.measurand[rows]]
    end
    out = copy(table)
    out.value = mu .+ table.sigma .* randn(rng, nrow(table))
    (pa = out, mean = mu)
end

# SCSH table (scsh.csv): variance D_X + D_V of the likelihood + N(0, se).
function simulate_scsh(log_xi, rng, design_file)
    table = CSV.read(design_file, DataFrame)
    mu = [exp(log_xi[24 + v.k]) + exp(log_xi[34]) for v in load_scsh(design_file)]
    out = copy(table)
    out.var_log = mu .+ table.se_var_log .* randn(rng, nrow(table))
    (scsh = out, mean = mu)
end

# Dataset `seed` at log_xi, design of design_dir (default the real data). Returns the tables sctl, events, pa, scsh
# (write_data) and truth = (log_xi, b, tc per cell, n_no_event, mean of the SCTL, PA and SCSH entries in table order).
function simulate_data(seed; log_xi = log_xi_true, design_dir = data_dir, pa_nodes = 6)
    length(log_xi) == 35 || error("log_xi: expected 35 values")
    s = simulate_sctl(log_xi, apoptosis_stream(seed, :sctl), design_dir)
    p = simulate_pa(log_xi, apoptosis_stream(seed, :pa), joinpath(design_dir, "pa.csv"); nodes = pa_nodes)
    c = simulate_scsh(log_xi, apoptosis_stream(seed, :scsh), joinpath(design_dir, "scsh.csv"))
    (sctl = s.sctl, events = s.events, pa = p.pa, scsh = c.scsh,
     truth = (; log_xi = collect(log_xi), s.truth..., mean_pa = p.mean, mean_scsh = c.mean, mean_sctl = s.truth.mean))
end

# Writes a dataset of simulate_data as sctl.csv, sctl_events.csv, pa.csv and scsh.csv to dir
# (load_sctl(dir), load_pa(joinpath(dir, "pa.csv")), load_scsh(joinpath(dir, "scsh.csv"))). The truth goes
# to true_parameters.txt.
function write_data(dir, data)
    mkpath(dir)
    CSV.write(joinpath(dir, "sctl.csv"), data.sctl)
    CSV.write(joinpath(dir, "sctl_events.csv"), data.events)
    CSV.write(joinpath(dir, "pa.csv"), data.pa)
    CSV.write(joinpath(dir, "scsh.csv"), data.scsh)
    write(joinpath(dir, "true_parameters.txt"), join(data.truth.log_xi, "\n") * "\n")
end
