# Figure 3 (c, d), conversion reaction model: relative error of the population-average (PA) mean (experiment 4) and the
# single-cell snapshot (SCSH) variance (experiment 7) of x2 against the number of model simulations for sigma points (SP),
# tensor Gauss-Hermite (GH) and Monte Carlo (MC) with 100, 1000, 10000 and 50000 draws (100 sets each).
#   julia accuracy_conversion.jl <outdir> <xi file>     (standard library only, a few seconds)
# Writes <outdir>/errors_conversion.csv; called by run_all.sh. Setting: random effects on k1, k2 (n_b = 2, 5 sigma points,
# alpha 0.7, beta 2, kappa 0), observable x2 in closed form, variance + 0.06^2, error sum |a - a_ref| / sum a_ref
# over the times 0:0.4:2.8. GH n^2 simulations, reference GH 60 (checked against GH 40). MC 100 independent
# sets per N.
using LinearAlgebra, Random, Printf

const outdir = ARGS[1]
mkpath(outdir)
const xi = parse.(Float64, readlines(ARGS[2]))
const ts = collect(0.0:0.4:2.8)
const sd = sqrt.(exp.(xi[5:6]))
const C_tech = 0.06^2

x2(b) = (k1 = exp(xi[1] + b[1]); k2 = exp(xi[2] + b[2]); k = k1 + k2; @. k1 / k + (k2 - k1) / k * exp(-k * ts))
function moments(B, wm, wc)
    Y = [x2(b) for b in B]
    m = sum(wm .* Y)
    m, sum(wc .* [(y .- m) .^ 2 for y in Y]) .+ C_tech
end
relerr(a, r) = sum(abs.(a .- r)) / sum(r)
gh(n) = (F = eigen(SymTridiagonal(zeros(n), sqrt.(1.0:n-1))); (F.values, F.vectors[1, :] .^ 2))
function gh_moments(n)
    x, w = gh(n)
    W = vec([w[i] * w[j] for i in 1:n, j in 1:n])
    moments(vec([sd .* [x[i], x[j]] for i in 1:n, j in 1:n]), W, W)
end
function sp_moments()
    L, a = 2, 0.7
    lam = a^2 * L - L
    c = sqrt(L + lam)
    B = [[0.0, 0.0], [c * sd[1], 0], [0, c * sd[2]], [-c * sd[1], 0], [0, -c * sd[2]]]
    wm = [lam / (L + lam); fill(1 / (2 * (L + lam)), 4)]
    moments(B, wm, wm .+ [1 - a^2 + 2, 0, 0, 0, 0])
end

mr, Cr = gh_moments(60)
m40, C40 = gh_moments(40)
@printf("reference check GH40 vs GH60: mean %.2e, variance %.2e\n", relerr(m40, mr), relerr(C40, Cr))
open(joinpath(outdir, "errors_conversion.csv"), "w") do io
    println(io, "model,method,n_sim,set,err_mean,err_var")
    m, C = sp_moments()
    println(io, "conversion,sp,5,0,$(relerr(m, mr)),$(relerr(C, Cr))")
    for n in 2:14
        m, C = gh_moments(n)
        println(io, "conversion,gh,$(n^2),0,$(relerr(m, mr)),$(relerr(C, Cr))")
    end
    rng = Xoshiro(20261019)
    for N in (100, 1000, 10000, 50000), set in 1:100
        B = [sd .* randn(rng, 2) for _ in 1:N]
        m, C = moments(B, fill(1 / N, N), fill(1 / (N - 1), N))
        println(io, "conversion,mc,$N,$set,$(relerr(m, mr)),$(relerr(C, Cr))")
    end
end
