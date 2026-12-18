# Modes of the 160 cells at the check point, by the inner multistart of AcceptedWarmStarts (n_draw 25, n_local 3,
# d_min 2, u_min 1e-3, seed 0) with the log joint density of sens_apoptosis.jl: the prior mean and the 25
# Latin-hypercube draws from the prior are evaluated, the prior mean and up to 3 draws (the best ones at
# prior-scaled distance > 2 from those taken) are refined by damped Newton steps with the exact Hessian, the
# best mode is kept. Production ODE settings. Phase multistart writes data/eta_apoptosis_gn.csv (Gauss-Newton phase), phase polish reads it
# and writes data/eta_apoptosis.csv (eta scale, exact Newton), the input of the other apoptosis scripts.
# Reads data/theta_apoptosis_check_point.txt. Run before the other apoptosis scripts (run_local.sh modes).
#   julia -t 8 --project=../../MixedEffectDataIntegration modes_sens_apoptosis.jl multistart
#   julia -t 8 --project=../../MixedEffectDataIntegration modes_sens_apoptosis.jl polish
include(joinpath(@__DIR__, "setup_apoptosis.jl"))
include(joinpath(@__DIR__, "sens_apoptosis.jl"))
using Distributions: Normal, quantile
using Random: randperm
t0 = time()
theta = read_vector(theta_file)
cells = sctl_cells()
ode = (; alg = Tsit5(), kwargs = (; abstol = 1e-8, reltol = 1e-12, maxiters = 10^4))
logf(cell, eta) = (try value_cell(cell, eta, theta) catch; -Inf end)
# Damped Newton ascent on log f: Gauss-Newton curvature (first-order sensitivities) to |grad| 1e-6, then exact
# Newton steps (second-order sensitivities) to |grad| 1e-10. Levenberg shift and Armijo backtracking on log f
# (steps below 1e-6 are taken without the test, which the noise of log f, about 1e-10, would fail).
const exact_phase = Ref(false)
function newton(cell, eta)
    eta = copy(eta)
    for exact in (false, true)
      for _ in 1:(exact ? 10 : 200)
        r = sens_cell(cell, eta, theta; ode, second_order = exact)
        g = maximum(abs, r.g_eta)
        g <= (exact ? 1e-10 : 1e-6) && break
        H = exact ? r.H_eta : r.H_gn
        lam = 0.0
        while true
            M = -Matrix(H) + lam * I
            if isposdef(M)
                d = M \ r.g_eta
                if maximum(abs, d) < 1e-6 || logf(cell, eta .+ d) >= r.logf + 1e-4 * dot(r.g_eta, d)
                    eta .+= d
                    break
                end
            end
            lam = lam == 0 ? 1e-6 * max(1, maximum(abs, H)) : 10lam
            lam > 1e14 && return eta, r.logf
        end
      end
      exact_phase[] || break
    end
    eta, logf(cell, eta)
end
function lhs(rng, d, n)
    u = Matrix{Float64}(undef, d, n)
    for k in 1:d
        u[k, :] .= (randperm(rng, n) .- rand(rng, n)) ./ n
    end
    u
end
phase = ARGS[1]       # multistart (Gauss-Newton phase, writes eta_apoptosis_gn.csv) or polish
gn_file = joinpath(script_dir, "data", "eta_apoptosis_gn.csv")
modes = Vector{Vector{Float64}}(undef, length(cells))
if phase == "polish"
    exact_phase[] = true
    start = read_modes(gn_file)
    Threads.@threads :greedy for i in eachindex(cells)
        modes[i] = newton(cells[i], start[i])[1]
    end
else
Threads.@threads :greedy for i in eachindex(cells)
    c = cells[i]
    m = prior_location(theta, c.c)
    sd = 1 ./ sqrt.(prior_precision(theta, c.c))
    u = 1e-3 .+ (1 - 2e-3) .* lhs(Xoshiro(i), 8, 25)
    draws = [m .+ sd .* quantile.(Normal(), u[:, j]) for j in 1:25]
    vals = [logf(c, d) for d in draws]
    starts = [m]
    for j in sortperm(vals; rev = true)
        (isfinite(vals[j]) && length(starts) <= 3) || break
        all(s -> norm((draws[j] .- s) ./ sd) > 2, starts) && push!(starts, draws[j])
    end
    best = (fill(NaN, 8), -Inf)
    for s in starts
        r = try newton(c, s) catch; (s, -Inf) end
        r[2] > best[2] && (best = r)
    end
    modes[i] = best[1]
end
write(gn_file, join((join(v, ",") for v in modes), "\n") * "\n")
end
@printf("modes done %.0f s\n", time() - t0)
res = [sens_cell(cells[i], modes[i], theta; ode) for i in eachindex(cells)]
@printf("max |grad eta| %.2e  sum F %.10f\n", maximum(maximum(abs, r.g_eta) for r in res), sum(r.F for r in res))
for e in 1:8
    @printf("experiment %d  F %.10f\n", e, sum(res[i].F for i in findall(==(e), cell_experiment)))
end
phase == "polish" && write(joinpath(script_dir, "data", "eta_apoptosis.csv"), join((join(v, ",") for v in modes), "\n") * "\n")
