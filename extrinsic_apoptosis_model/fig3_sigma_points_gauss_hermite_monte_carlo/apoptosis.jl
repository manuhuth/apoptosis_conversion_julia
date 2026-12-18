# Figure 3 (a, b), apoptosis model: Gauss-Hermite (GH) reference and scatter data of one population-average (PA) time
# course. Uses the submodule ExtrinsicApoptosis of MixedEffectDataIntegration (make_lin_p, pa_points, solve_ode_PA,
# load_pa) and the sigma-point weights of the core (population_average.jl).
#   julia -t 8 --project=../../MixedEffectDataIntegration apoptosis.jl <outdir> <xi file> <name> <e>
# Reads: <xi file> (apoptosis estimate). Writes into <outdir>: reference_mean_<name>_<e>.txt, reference_covariance_<name>_<e>.txt (GH 24
# reference), errors_gh_<name>_<e>.csv (GH 3D n = 2..24, 7D tensor GH n = 2..4, 15 sigma points) and
# scatter_<name>_<e>.csv (1000 Monte Carlo draws, seed 30 + e, and the 15 sigma points; read by plot_figure3.py).
# Used by run_all.sh with <name> = weighted_start334, <e> = 10 (PA time course 500 ng/ml).
# Setting: 7 random effects of CD95-HeLa (CD95R0 FADD0 p55_0 BID0 PrER0 PrNES0 V), PA time courses 9 and 10, 15 sigma points
using LinearAlgebra, Random, Printf, Statistics, StaticArrays, SciMLBase
using MixedEffectDataIntegration: sigma_point_weights
using MixedEffectDataIntegration.ExtrinsicApoptosis: make_lin_p, pa_points, solve_ode_PA, load_pa, idx_p_CD95, idx_b_CD95
const ut_w = sigma_point_weights(7)                                    # weights of the 15 sigma points
sigma_points(lD) = first.(pa_points(lD, idx_b_CD95, :sigma_points, 0))  # the 15 sigma points
const outdir, name = ARGS[1], ARGS[3]
const xi = parse.(Float64, readlines(ARGS[2]))
const pa = load_pa()
mkpath(outdir)
const lbeta, lD = xi[1:24], xi[25:35]
const Dk = [exp(lD[idx_b_CD95[k]]) for k in 1:8]      # variances of the 8 random effects (alpha last)
dset(e) = pa.tc[e - 8]                                # pa.tc holds the PA time courses 9 and 10
const grid = collect(0.0:1.0:85.0)

# raw outputs at points B (vectors of SVector{8}), n_points x n_t x 6, threaded
function raw_outputs(B, d, ts)
    Y = zeros(length(B), length(ts), 6)
    Threads.@threads :greedy for j in eachindex(B)
        lin_p = make_lin_p(lbeta, B[j], idx_p_CD95)
        sol = solve_ode_PA(lin_p, d.L, ts)
        (SciMLBase.successful_retcode(sol) && length(sol.u) == length(ts)) || error("solve failed at point $j")
        for (k, u) in enumerate(sol.u)
            Y[j, k, :] .= lin_p[18] .* (u[1] + u[2], u[4], u[3], u[5] + u[6], u[7], u[8])
        end
    end
    Y
end
post(m) = hcat(m[:, 1:4] ./ sum(m[1, 1:4]), m[:, 5:6] ./ sum(m[1, 5:6]))
relerr(a, r) = sum(abs.(a .- r)) / sum(r)
# weighted mean (n_t x 6) and covariance (n_t x 6 x 6)
function moments(Y, wm, wc)
    m = dropdims(sum(wm .* Y; dims = 1); dims = 1)
    C = zeros(size(Y, 2), 6, 6)
    for j in axes(Y, 1), t in axes(Y, 2), a in 1:6, b in 1:6
        C[t, a, b] += wc[j] * (Y[j, t, a] - m[t, a]) * (Y[j, t, b] - m[t, b])
    end
    m, C
end
write_arr(f, A) = open(io -> foreach(x -> println(io, x), vec(A)), joinpath(outdir, f), "w")
read_arr(f, dims) = reshape(parse.(Float64, readlines(joinpath(outdir, f))), dims)

gh(n) = (F = eigen(SymTridiagonal(zeros(n), sqrt.(1.0:n-1))); (F.values, F.vectors[1, :] .^ 2))
function gh3(n)
    x, w = gh(n); s = sqrt.(Dk)
    B = SVector{8,Float64}[]; W = Float64[]
    for i in 1:n, j in 1:n, k in 1:n
        push!(B, SVector(s[1] * x[i], s[2] * x[j], s[3] * x[k], 0, 0, 0, 0, 0)); push!(W, w[i] * w[j] * w[k])
    end
    B, W
end
# moments from the 3D grid outputs (b_4..7 = 0) with factors E[e^b_V], E[e^2b_V], E[e^b_BID], E[e^2b_BID]
function moments_factored(Y, W, fV, gV, fB, gB)
    mB = [1, 1, 1, 1, fB, fB]
    m = fV .* dropdims(sum(W .* Y; dims = 1); dims = 1) .* mB'
    S2 = zeros(size(Y, 2), 6, 6)
    for j in axes(Y, 1), t in axes(Y, 2), a in 1:6, b in 1:6
        S2[t, a, b] += W[j] * Y[j, t, a] * Y[j, t, b]
    end
    gm(a, b) = a > 4 && b > 4 ? gB : (a > 4 || b > 4 ? fB : 1.0)
    C = [gV * gm(a, b) * S2[t, a, b] - m[t, a] * m[t, b] for t in axes(Y, 2), a in 1:6, b in 1:6]
    m, C
end
ut_wc = [ut_w[1] + (1 - 0.7^2 + 2); ut_w[2:end]]

e = parse(Int, ARGS[4]); d = dset(e); nt = length(grid)
exact = (exp(Dk[7] / 2), exp(2Dk[7]), exp(Dk[4] / 2), exp(2Dk[4]))
res = Dict{Int,Any}()
for n in 2:24
    t = time(); B, W = gh3(n); Y = raw_outputs(B, d, grid)
    res[n] = (Y, W, moments_factored(Y, W, exact...))
    @printf("gh3 n %2d  %6d solves  %.1f s\n", n, length(B), time() - t); flush(stdout)
end
mr, Cr = res[24][3]
write_arr("reference_mean_$(name)_$e.txt", mr); write_arr("reference_covariance_$(name)_$e.txt", Cr)
io = open(joinpath(outdir, "errors_gh_$(name)_$e.csv"), "w"); println(io, "model,method,n_sim,set,err_mean,err_var")
for n in 2:24
    m, C = res[n][3]
    println(io, "apoptosis_$e,gh3,$(n^3),0,$(relerr(post(m), post(mr))),$(relerr(C, Cr))")
end
# tensor GH over all 7 random effects: the n^3 ODE grid times n-node GH for the V and BID0 factors,
# PrER0 and PrNES0 integrate to 1. Same value as the 7D grid of n^7 solves.
for n in 2:4
    x, w = gh(n); f(s, c) = sum(w .* exp.(c * s .* x))
    Y, W, _ = res[n]
    m, C = moments_factored(Y, W, f(sqrt(Dk[7]), 1), f(sqrt(Dk[7]), 2), f(sqrt(Dk[4]), 1), f(sqrt(Dk[4]), 2))
    println(io, "apoptosis_$e,gh7,$(n^7),0,$(relerr(post(m), post(mr))),$(relerr(C, Cr))")
end
B = sigma_points(lD); Ysp = raw_outputs(B, d, grid)
m, C = moments(Ysp, ut_w, ut_wc)
println(io, "apoptosis_$e,sp,15,0,$(relerr(post(m), post(mr))),$(relerr(C, Cr))"); close(io)
@printf("convergence n=20 vs 24: mean %.2e  var %.2e\n", relerr(post(res[20][3][1]), post(mr)), relerr(res[20][3][2], Cr))
# scatter data for panels (a), (b): 1000 MC draws and the 15 sigma points, t = 30, 60
rng = Xoshiro(30 + e)
Bmc = [SVector{8,Float64}((sqrt.(Dk[1:7]) .* randn(rng, 7))..., 0.0) for _ in 1:1000]
i30, i60 = findfirst(==(30.0), grid), findfirst(==(60.0), grid)
open(joinpath(outdir, "scatter_$(name)_$e.csv"), "w") do io
    println(io, "kind,j,b_p55,b_BID0,p30_30,p18_30,p30_60,p18_60")
    for (kind, BB, YY) in (("mc", Bmc, raw_outputs(Bmc, d, grid)), ("sp", B, Ysp)), j in eachindex(BB)
        println(io, "$kind,$j,$(BB[j][3]),$(BB[j][4]),$(YY[j, i30, 3]),$(YY[j, i30, 4]),$(YY[j, i60, 3]),$(YY[j, i60, 4])")
    end
end
