# Gauss-Hermite nodes of the apoptosis population-average (PA) means (6 per dimension over CD95R0, FADD0, p55_0, the other random
# effects 0) propagated to the scatter outputs of Figure 3 (a): p30 and p18 + p18i at 30 and 60 min, experiment 10.
# Same points (gh3) and solves (raw_outputs) as apoptosis.jl. Writes <outcsv> (read by plot_figure3.py), called by run_all.sh.
#   julia -t 8 --project=../../MixedEffectDataIntegration gh_scatter_apoptosis.jl <outcsv> <xi file> [e = 10] [n = 6]
using LinearAlgebra, StaticArrays, SciMLBase
using MixedEffectDataIntegration.ExtrinsicApoptosis: make_lin_p, solve_ode_PA, load_pa, idx_p_CD95, idx_b_CD95
const xi = parse.(Float64, readlines(ARGS[2]))
const e = length(ARGS) > 2 ? parse(Int, ARGS[3]) : 10
const n = length(ARGS) > 3 ? parse(Int, ARGS[4]) : 6
const lbeta, lD = xi[1:24], xi[25:35]
const Dk = [exp(lD[idx_b_CD95[k]]) for k in 1:8]
const d = load_pa().tc[e - 8]
const ts = [30.0, 60.0]
gh(n) = (F = eigen(SymTridiagonal(zeros(n), sqrt.(1.0:n-1))); (F.values, F.vectors[1, :] .^ 2))
x, w = gh(n); s = sqrt.(Dk)
idx = [(i, j, k) for i in 1:n for j in 1:n for k in 1:n]
B = [SVector(s[1] * x[i], s[2] * x[j], s[3] * x[k], 0, 0, 0, 0, 0.0) for (i, j, k) in idx]
Y = zeros(length(B), 2, 2)
Threads.@threads :greedy for m in eachindex(B)
    lin_p = make_lin_p(lbeta, B[m], idx_p_CD95)
    sol = solve_ode_PA(lin_p, d.L, ts)
    (SciMLBase.successful_retcode(sol) && length(sol.u) == length(ts)) || error("solve failed at node $m")
    for (t, u) in enumerate(sol.u)
        Y[m, t, 1] = lin_p[18] * u[3]; Y[m, t, 2] = lin_p[18] * (u[5] + u[6])
    end
end
open(ARGS[1], "w") do io
    println(io, "kind,j,i_CD95,i_FADD,i_p55,b_CD95,b_FADD,b_p55,b_BID0,weight,p30_30,p18_30,p30_60,p18_60")
    for (m, (i, j, k)) in enumerate(idx)
        println(io, "gh,$m,$i,$j,$k,$(B[m][1]),$(B[m][2]),$(B[m][3]),0.0,$(w[i] * w[j] * w[k]),$(Y[m,1,1]),$(Y[m,1,2]),$(Y[m,2,1]),$(Y[m,2,2])")
    end
end
