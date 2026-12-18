# Hessian of a data combination's objective over its free entries at a certified refit (refit.jl), with the mode
# selection rule of common.jl at every evaluation point.
#   julia -t 8 --project=../../MixedEffectDataIntegration hessian_mc.jl <COMB> <start k> <refit dir> <outdir>
# Reads the refit (parameter_estimate.txt, random_effect_modes.csv, library.csv, summary.csv) of <refit dir>
# (results/refit_<COMB>_rank<r>_start<k>).
# Writes objective_check.csv, hessian_free.csv, free.csv, eigenvalues.csv, switches.csv and the columns cols/col_<j>.csv into <outdir>.
# Production setting of Figure 7 (sctl_scsh): H_STEP=3e-4 FIX_MODE_CELLS=160 (see run_local.sh). H_STEP (default 1e-2) sets h.
# As hessian.jl (exact-Hessian trust-region Newton inner solve, central differences of the exact first-order conditional
# estimation with interaction (FOCEI) gradient, PA/SCSH block by ForwardDiff,
# hessian_free = sym(H_FOCEI[FREE, FREE]) + H_extra[FREE, FREE], columns written one file each), with one change: at
# xi +- h e_j the modes are select_modes(FOCEI_EXACT, ...) with candidates the refit modes and the refit library (no prior
# draws). Columns where a cell's selected mode is not the continued one are listed in switches.csv: there the objective is
# not smooth within +- h and the column is not a curvature.
include(joinpath(@__DIR__, "common.jl"))
using LinearAlgebra: Symmetric, eigvals

const REFIT, OUT = ARGS[3], ARGS[4]
const H_STEP = parse(Float64, get(ENV, "H_STEP", "1e-2"))    # step of the central differences, default 1e-2
mkpath(joinpath(OUT, "cols"))

xi = read_start(joinpath(REFIT, "parameter_estimate.txt"))
b = read_b(joinpath(REFIT, "random_effect_modes.csv"))
library = read_library(joinpath(REFIT, "library.csv"))
summary = CSV.read(joinpath(REFIT, "summary.csv"), DataFrame)
F_refit = summary.objective_estimate[1]
summary.certified[1] || error("refit not certified, no Hessian")
F_extra = -log_likelihood_pa_scsh(xi)
H_extra = ForwardDiff.hessian(x -> -log_likelihood_pa_scsh(x), xi)
t_F = @elapsed F_sctl, _, b = focei_gradient(DM, FOCEI_EXACT, xi, b)
F = F_sctl + F_extra
println("COMB $COMB start $K  free $(length(FREE))  cells $N_CELLS  objective $F  refit $F_refit  difference $(F - F_refit)  ($(round(t_F; digits = 1)) s)")
write(joinpath(OUT, "objective_check.csv"), "combination,start,objective,objective_reference,difference\n$COMB,$K,$F,$F_refit,$(F - F_refit)\n")
abs(F - F_refit) <= 1e-6 || error("objective at the refit $F, refit $F_refit, |difference| > 1e-6")

col(j) = joinpath(OUT, "cols", "col_$j.csv")
sw(j) = joinpath(OUT, "cols", "switch_$j.csv")
function gradient_at(x)
    b_sel, table, _ = select_modes(FOCEI_EXACT, x, b, library; n_prior = 0)
    _, g, b_new = focei_gradient(DM, FOCEI_EXACT, x, b_sel)
    for i in FIX_MODE_CELLS    # a fixed cell whose inner solve leaves its branch is listed as a switch (kind fixed_jump)
        s = maximum(abs.(b_new[i] .- b[i]))
        s > 0.1 && (table[i, :switched] = true; table[i, :kind] = "fixed_jump"; table[i, :shift] = s)
    end
    g, table
end
for (n, j) in enumerate(FREE)
    isfile(col(j)) && continue
    t = @elapsed begin
        e = zeros(35); e[j] = H_STEP
        (gp, tp), (gm, tm) = gradient_at(xi .+ e), gradient_at(xi .- e)
        c = (gp .- gm) ./ (2H_STEP)
    end
    s = vcat(insertcols!(tp[tp.switched, :], 1, :column => j, :side => "+"), insertcols!(tm[tm.switched, :], 1, :column => j, :side => "-"))
    CSV.write(sw(j), s)
    write(col(j) * ".tmp", join(c, "\n") * "\n"); mv(col(j) * ".tmp", col(j); force = true)
    println("column $j ($n of $(length(FREE))) $(round(t; digits = 1)) s  switches $(nrow(s))"); flush(stdout)
end
all(isfile ∘ col, FREE) || (println("columns incomplete, no H"); exit(0))

H_focei = reduce(hcat, [parse.(Float64, filter(!isempty, readlines(col(j)))) for j in FREE])[FREE, :]
H = (H_focei .+ H_focei') ./ 2 .+ H_extra[FREE, FREE]
dfs = filter(d -> nrow(d) > 0, [CSV.read(sw(j), DataFrame) for j in FREE])
switches = isempty(dfs) ? DataFrame(column = Int[]) : reduce(vcat, dfs)
CSV.write(joinpath(OUT, "switches.csv"), switches)
ev = eigvals(Symmetric(H))
open(io -> foreach(i -> println(io, join(H[i, :], ",")), axes(H, 1)), joinpath(OUT, "hessian_free.csv"), "w")
write(joinpath(OUT, "free.csv"), join(FREE, "\n") * "\n")
write(joinpath(OUT, "eigenvalues.csv"), join(ev, "\n") * "\n")
println("H over $(length(FREE)) free entries: max |H_FOCEI - H_FOCEI'| $(maximum(abs.(H_focei .- H_focei'))), eigenvalues ",
        "$(extrema(ev)), negative $(count(<(0), ev)), mode switches in $(length(unique(switches.column))) columns")
