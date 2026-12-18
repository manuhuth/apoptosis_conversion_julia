# Mode-consistent refinement of one fit of a data combination, started at its multistart estimate.
#   julia -t 8 --project=../../MixedEffectDataIntegration refit.jl <COMB> <start k> <outdir>
# Reads the multistart endpoint (parameter estimate, random effect modes, last trace line) of the start from
# data/multistart_fit_<COMB> (common.jl).
# Production settings of Figure 7 (see run_local.sh): stage 1 with MU0=1e-6, stage 2 (sctl_scsh) continues the finished
# stage-1 outdir with CONTINUE=1 FIX_MODE_CELLS=160 GTOL_RESTART=Inf MU0=1e-6.
# Environment: MU0 (InteriorPointBFGS initial barrier parameter, default 0.1), GTOL_RESTART (default 4e-3),
# CONTINUE (1 = continue a finished outdir, see below), FIX_MODE_CELLS (common.jl, default empty): cells kept on their
# committed mode, with log f(B) - log f(A) and the objective difference of their best other library mode B logged at every
# certification and at the end (fixed_gap.csv). With CONTINUE the previous certification does not hold for the new
# objective, so a new round runs from the endpoint.
# Fixed settings: at most 1000 iterations in total, 100 prior draws per cell at the selections during the fit, 500 at the
# certification of an endpoint, selection at every 10th accepted iterate, at most 5 rounds.
#
# Objective, exactly the multistart one: weighted first-order conditional estimation with interaction (FOCEI) of the SCTL
# cells of the combination (NoLimits internals through ExtrinsicApoptosis.focei_gradient, the function the Hessian uses)
# plus -(log likelihood of PA + SCSH) of the combination, in optimizer coordinates (to_optimizer_parameters), optimizer
# bounds, InteriorPointBFGS defaults as the multistart fit. The modes follow common.jl:
#   - every evaluation (trial points included): select_modes without prior draws over the modes committed at the last
#     accepted iterate and the library, then the FOCEI value and gradient at the selected modes. So the objective at every
#     point is the FOCEI objective at the best known branch of every cell, not at whichever branch the warm solve reaches,
#   - every 10th accepted iterate: select_modes with 100 draws, the callback returns :refresh when a mode changed
#     (refresh = true, InteriorPointBFGS re-evaluates value and gradient there),
#   - certification: at the start point and at every endpoint select_modes with 500 draws. A round ends at the
#     InteriorPointBFGS stop. If the certification changes a mode, the next round starts there with the selected modes. If it
#     changes none but the interior gradient sup-norm at the exact inner solve exceeds GTOL_RESTART, the next round restarts
#     InteriorPointBFGS there (fresh state). At most 5 rounds of both kinds together, 1000 iterations in total.
#     The fit is certified when the certification at its endpoint changes no mode.
# Final: modes refined by the exact inner solve of the Hessian (FOCEI_EXACT, same branch), objective and gradient there.
# Files in outdir: cert_round<r>.csv (per-cell selection table), trace.csv (round, iteration, time, objective, parameters),
# parameter_estimate.txt, random_effect_modes.csv, library.csv (distinct modes per cell, for hessian_mc.jl), summary.csv.
# CONTINUE=1 with summary.csv in outdir: the finished endpoint is renamed to summary_round<r>.csv,
# parameter_estimate_round<r>.txt, random_effect_modes_round<r>.csv, library_round<r>.csv (r = its rounds), and the fit
# continues from the parameter estimate, modes and library there with the restart rule above (no new certification, the
# end certification of round r holds). Rounds, iterations, trace and cert_round<r>.csv continue, the maximum of 5 rounds and
# 1000 iterations count the previous runs.
include(joinpath(@__DIR__, "common.jl"))
using InteriorPointBFGS: IPBFGS, ipbfgs
using LinearAlgebra: norm

const OUT = ARGS[3]
const ITERATIONS, N_FIT, N_CERT, EVERY, MAX_ROUNDS = 1000, 100, 500, 10, 5
const MU0 = parse(Float64, get(ENV, "MU0", "0.1"))    # InteriorPointBFGS initial barrier parameter, 0.1 = its default
const GTOL_RESTART = parse(Float64, get(ENV, "GTOL_RESTART", "4e-3"))
mkpath(OUT)
const CONTINUE = get(ENV, "CONTINUE", "0") == "1" && isfile(joinpath(OUT, "summary.csv"))
isfile(joinpath(OUT, "summary.csv")) && !CONTINUE && (println("summary.csv exists, done"); exit(0))
t_start = time()
elapsed() = round(time() - t_start; digits = 1)

xi0 = read_start(fit_file("parameter_estimate", "txt"))
b = read_b(fit_file("random_effect_modes", "csv"))
F_multistart = last_objective(fit_file("trace", "csv"))
length(b) == N_CELLS || error("b has $(length(b)) cells, data model $N_CELLS")
println("COMB $COMB start $K  cells $N_CELLS  free $(length(FREE))  MU0 $MU0  GTOL_RESTART $GTOL_RESTART  CONTINUE $CONTINUE  ",
        "FIX_MODE_CELLS $FIX_MODE_CELLS  threads $(Threads.nthreads())"); flush(stdout)

theta_fixed = to_optimizer_parameters(xi0)
full_theta(u) = (t = convert(Vector{eltype(u)}, copy(theta_fixed)); t[FREE] = u; t)
extra(u) = -log_likelihood_pa_scsh(from_optimizer_parameters(full_theta(u)))

# value and gradient in the free optimizer coordinates, modes warm-started at b_warm (committed modes)
b_warm = b
last_eval = Ref{Any}(nothing)
function fg(u)
    xi = from_optimizer_parameters(full_theta(u))
    b_sel, _, _ = select_modes(FOCEI_FIT, xi, b_warm, library; n_prior = 0)
    F, g_xi, b_new = focei_gradient(DM, FOCEI_FIT, xi, b_sel)
    last_eval[] = (u = copy(u), b = b_new)
    F + extra(u), (g_xi ./ dtheta_dxi(xi))[FREE] .+ ForwardDiff.gradient(extra, u)
end
function certify(u, r)
    global b_warm
    xi = from_optimizer_parameters(full_theta(u))
    t = @elapsed b_sel, table, lib = select_modes(FOCEI_FIT, xi, b_warm, library; n_prior = N_CERT)
    CSV.write(joinpath(OUT, "cert_round$r.csv"), table)
    println("certification round $r: switched cells $(table.cell[table.switched]) gains ",
            round.(table.gain[table.switched]; sigdigits = 4), " ($(round(t; digits = 1)) s)"); flush(stdout)
    b_warm = b_sel
    global library = lib
    log_gap(FOCEI_FIT, u, "round$r")
    any(table.switched)
end
function log_gap(focei, u, label)    # fixed cells: log f(B) - log f(A) and F(B) - F(A), also in fixed_gap.csv
    for i in FIX_MODE_CELLS
        r = fixed_gap(focei, from_optimizer_parameters(full_theta(u)), b_warm, library, i)
        println("  fixed cell $i ($label): log f(B) - log f(A) $(r.gap)  F(B) - F(A) $(r.dF)"); flush(stdout)
        open(io -> println(io, "$label,$i,$(r.gap),$(r.dF)"), joinpath(OUT, "fixed_gap.csv"), "a")
    end
end
function endpoint(u)    # exact inner solve on the committed branch: F, gradient, at_bound, interior sup-norm, modes
    xi = from_optimizer_parameters(full_theta(u))
    F_sctl, g_xi, b_hat = focei_gradient(DM, FOCEI_EXACT, xi, b_warm)
    g = (g_xi ./ dtheta_dxi(xi))[FREE] .+ ForwardDiff.gradient(extra, u)
    at_bound = (u .<= theta_lb[FREE] .+ 1e-6) .| (u .>= theta_ub[FREE] .- 1e-6)
    (F = F_sctl + extra(u), g = g, b = b_hat, at_bound = at_bound, gmax = maximum(abs.(g[.!at_bound]); init = 0.0))
end

library = no_library()
u = clamp_inside(to_optimizer_parameters(xi0))[FREE]    # InteriorPointBFGS needs a strictly interior start
F0_fit, _ = fg(u)    # multistart modes, fit inner solve
println("objective at the multistart estimate with the multistart modes $F0_fit (multistart trace $F_multistart, difference $(F0_fit - F_multistart))"); flush(stdout)
trace_file = joinpath(OUT, "trace.csv")
ep, gmax = nothing, Inf    # endpoint() of the last certified round end
if CONTINUE
    prev = CSV.read(joinpath(OUT, "summary.csv"), DataFrame)
    r_prev = prev.rounds[1]
    for (f, e) in (("summary", "csv"), ("parameter_estimate", "txt"), ("random_effect_modes", "csv"), ("library", "csv"))    # keep the finished endpoint
        mv(joinpath(OUT, "$f.$e"), joinpath(OUT, "$(f)_round$r_prev.$e"))
    end
    u = clamp_inside(to_optimizer_parameters(read_start(joinpath(OUT, "parameter_estimate_round$r_prev.txt"))))[FREE]
    b_warm, library = read_b(joinpath(OUT, "random_effect_modes_round$r_prev.csv")), read_library(joinpath(OUT, "library_round$r_prev.csv"))
    gmax, certified = prev.gradient_max_interior[1], prev.certified[1]
    isempty(FIX_MODE_CELLS) || (certified = false)    # new objective (fixed cells), so a new round runs from this endpoint
    println("CONTINUE after round $r_prev ($(prev.iterations[1]) iterations, stop $(prev.status[1]), certified $certified, ",
            "|g| interior $gmax): F $(fg(u)[1]), summary objective $(prev.objective_estimate[1])"); flush(stdout)
    round_no, left, it_offset, t_offset = r_prev, ITERATIONS - prev.iterations[1], 0, 0.0
else
    changed = certify(u, 0)
    round_no, left, it_offset, t_offset = 0, ITERATIONS, 0, 0.0
end
status = CONTINUE ? Symbol(prev.status[1]) : :none
CONTINUE || (certified = !changed)
trace = open(trace_file, CONTINUE ? "a" : "w")
while left > 0 && round_no < MAX_ROUNDS && (round_no == 0 || !certified || gmax > GTOL_RESTART)
    round_no > 0 && certified && println("restart: |g| interior $gmax > GTOL_RESTART $GTOL_RESTART")
    global round_no += 1
    function callback(state)
        global b_warm
        it = it_offset + state.iter
        println(trace, join([round_no; it; t_offset + elapsed(); state.f; from_optimizer_parameters(full_theta(state.x))], ","))
        flush(trace)
        println("round $round_no iteration $it  F $(state.f)  $(elapsed()) s"); flush(stdout)
        (last_eval[] === nothing || last_eval[].u != state.x) && fg(state.x)    # modes at the accepted iterate
        jumps = count(i -> maximum(abs.(last_eval[].b[i] .- b_warm[i])) > 0.1, 1:N_CELLS)
        jumps > 0 && println("  committed modes moved by more than 0.1 in $jumps cells")
        b_warm = last_eval[].b                                                   # commit
        if it % EVERY == 0
            b_sel, table, lib = select_modes(FOCEI_FIT, from_optimizer_parameters(full_theta(state.x)), b_warm, library; n_prior = N_FIT)
            global library = lib
            if any(table.switched)
                println("  selection switched cells $(table.cell[table.switched]), refresh"); flush(stdout)
                b_warm = b_sel
                return :refresh
            end
        end
        false
    end
    res = ipbfgs(fg, u, theta_lb[FREE], theta_ub[FREE], IPBFGS(; maxiters = left, μ0 = MU0); callback)
    global u, status = res.x, res.status
    global left -= res.iterations
    global it_offset, t_offset = 0, 0.0    # the next round counts from 0
    fg(u); global b_warm = last_eval[].b
    println("round $round_no stop $status after $(res.iterations) iterations, F $(res.f)"); flush(stdout)
    global certified = !certify(u, round_no)
    global ep = certified ? endpoint(u) : nothing
    global gmax = ep === nothing ? Inf : ep.gmax
    println("round $round_no end: certified $certified  |g| interior $gmax"); flush(stdout)
end
close(trace)

# final: exact inner solve on the selected branch
xi_hat = from_optimizer_parameters(full_theta(u))
F_hat, g, b_hat, at_bound = ep === nothing ? endpoint(u) : ep    # ep is at u and b_warm when the last round was certified
write(joinpath(OUT, "parameter_estimate.txt"), join(xi_hat, "\n") * "\n")
write_b(joinpath(OUT, "random_effect_modes.csv"), b_hat)
write_library(joinpath(OUT, "library.csv"), library)
CSV.write(joinpath(OUT, "summary.csv"),
          DataFrame(combination = COMB, start = K, objective_multistart = F_multistart, objective_multistart_modes = F0_fit,
                    objective_estimate = F_hat, rounds = round_no, status = string(status), iterations = ITERATIONS - left,
                    certified = certified, gradient_max_interior = maximum(abs.(g[.!at_bound]); init = 0.0),
                    n_at_bound = count(at_bound), max_parameter_change = maximum(abs.(xi_hat .- xi0)),
                    seconds = time() - t_start))
log_gap(FOCEI_EXACT, u, "final")
println("objective $F_hat (multistart $F_multistart)  certified $certified  rounds $round_no  |g| interior ",
        maximum(abs.(g[.!at_bound]); init = 0.0), "  $(elapsed()) s")
