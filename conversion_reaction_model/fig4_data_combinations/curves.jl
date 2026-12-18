# Model curves of Figure 4 at the best fit of each scenario (../fits/results/<SCEN>/parameter_estimate.txt), written to data/.
#   julia -t 8 --project=../../MixedEffectDataIntegration curves.jl      (from this folder; any directory works)
# Reads  ../fits/results/<SCEN>/parameter_estimate.txt (log_xi, 7 lines). Writes data/curves_<SCEN>.csv, data/events_<SCEN>.csv and
# data/event_percentiles.csv, read by plot_fig4_data_combinations.py.
# Panel (a): 1000 simulated cells per scenario, seed Xoshiro(k) for scenario k: (log k1, log k2, log tau) ~ N(beta, D),
# measurement s x2(t) + N(0, 0.06^2) on a grid and the event time (first upward crossing of x2 over x1(0) tau / s,
# closed form) + N(0, 0.06^2), 3 (the end of the experiment, as in sctl_events.csv) without a crossing before 3.
# Negative event times are kept; event times are only capped at 3.
# Panel (b): SCTL mean s E[x2] and PA mean E[x2], SCSH variance (+ 0.06^2) by Gauss-Hermite with 12 nodes, as in the
# fit. Event percentiles (10, 25, 50, 75, 90 %) from 1e5 simulated cells, seed Xoshiro(100 + k).
using MixedEffectDataIntegration.ConversionReaction: x2_closed_form, x2_mean_variance, lin_sigma_noise
using CSV, DataFrames, Random

const SCENARIOS = ["SCTL_PA_SCSH", "PA_SCSH", "SCTL_SCSH", "SCTL_PA", "SCTL", "PA", "SCSH"]
const T_END, N_CELLS, N_EVENT, SD = 3.0, 1000, 100_000, 0.06
grid = collect(0:0.02:T_END)

# linear-interpolation quantile of a sorted vector (type 7)
quantile_sorted(v, p) = (h = (length(v) - 1) * p + 1; i = floor(Int, h); i == length(v) ? v[i] : v[i] + (h - i) * (v[i + 1] - v[i]))

function event_time(k1, k2, s, tau)
    thr = k1 / (k1 + k2) * tau / s                       # threshold on x2
    x2_0, x2_inf = k2 / (k1 + k2), k1 / (k1 + k2)
    (x2_0 < thr < x2_inf) || return Inf                  # no upward crossing
    -log((k1 - thr * (k1 + k2)) / (k1 - k2)) / (k1 + k2)
end

draw_cells(rng, xi, n) = [xi[[1, 2, 4]] .+ sqrt.(exp.(xi[5:7])) .* randn(rng, 3) for _ in 1:n]
noisy_event(rng, c, s) = (t = event_time(exp(c[1]), exp(c[2]), s, exp(c[3])); t < T_END ? min(t + SD * randn(rng), T_END) : T_END)

const DATA_OUT = joinpath(@__DIR__, "data")
mkpath(DATA_OUT)
pct = DataFrame(scenario = String[], q10 = Float64[], q25 = Float64[], q50 = Float64[], q75 = Float64[], q90 = Float64[])
for (k, sc) in enumerate(SCENARIOS)
    xi = parse.(Float64, readlines(joinpath(@__DIR__, "..", "fits", "results", sc, "parameter_estimate.txt")))
    rng = Xoshiro(k)
    cells = draw_cells(rng, xi, N_CELLS)
    s = exp(xi[3])
    Y = [s * x2_closed_form(exp(c[1]), exp(c[2]), t) + SD * randn(rng) for c in cells, t in grid]
    q(p) = [quantile_sorted(sort(Y[:, j]), p) for j in eachindex(grid)]
    m, V = x2_mean_variance(xi, grid; nodes = 12)
    CSV.write(joinpath(DATA_OUT, "curves_$sc.csv"), DataFrame(t = grid, sctl_q05 = q(0.05), sctl_q50 = q(0.5), sctl_q95 = q(0.95),
                                               sctl_mean = s .* m, pa_mean = m,
                                               scsh_var = V .+ lin_sigma_noise^2))
    T = [noisy_event(rng, c, s) for c in cells]
    # PA, SCSH and PA_SCSH give the same file (all cells censored at 3): it is written once, as events_PA.csv
    sc in ("SCSH", "PA_SCSH") || CSV.write(joinpath(DATA_OUT, "events_$sc.csv"), DataFrame(T = T))
    rng_e = Xoshiro(100 + k)
    TE = sort([noisy_event(rng_e, c, s) for c in draw_cells(rng_e, xi, N_EVENT)])
    push!(pct, (sc, (quantile_sorted(TE, p) for p in (0.1, 0.25, 0.5, 0.75, 0.9))...))
    println(sc, ": events before 3 ", count(<(T_END), T), " of ", N_CELLS, ", ", count(<(T_END), TE), " of ", N_EVENT,
            ", min ", round(minimum(TE); digits = 3))
end
CSV.write(joinpath(DATA_OUT, "event_percentiles.csv"), pct)
