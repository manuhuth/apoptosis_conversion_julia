# Figure 3 (c, d), apoptosis model: relative error of the mean and the variance against the number
# of model simulations for sigma points (SP), tensor Gauss-Hermite (GH) and Monte Carlo (MC), population-average (PA) time
# courses of experiments 9 and 10 combined.
#   julia -t 8 --project=../../MixedEffectDataIntegration accuracy_apoptosis.jl <outdir> gh <xi file>
#   julia -t 8 --project=../../MixedEffectDataIntegration accuracy_apoptosis.jl <outdir> mc <xi file> <N> <sets> <seed>
# Mode gh writes reference_mean_{9,10}.txt, reference_covariance_{9,10}.txt and errors_gauss_hermite_sigma_points.csv into <outdir>; mode mc reads the
# reference files from <outdir> and writes errors_monte_carlo_<N>_<seed>.csv (<sets> sets, set label seed * 1000 + k).
# Called by run_all.sh. Setting as in apoptosis.jl: 7 random effects of CD95-HeLa (CD95R0 FADD0 p55_0 BID0
# PrER0 PrNES0 V), raw outputs y = V (p55 + DISCp55, p43, p30, p18 + p18i, BID, tBID) on the grid 0:1:85 min,
# mean error on the normalised means of the likelihood, variance error on the raw 6 x 6 covariance per time point.
# Error of the two experiments combined: sum over both of |a - a_ref| divided by the sum over both of a_ref.
# GH: n^3 simulations on the grid over CD95R0, FADD0, p55_0. V and BID0 enter the outputs as independent
# log-normal factors (diagonal D) with closed-form moments, PrER0 and PrNES0 do not enter. Reference GH 24.
# SP: the 15 sigma points (unscented transform, alpha 0.7, beta 2, kappa 0). MC: independent sets of N
# draws over all 7 random effects, the same draws for both experiments.
using LinearAlgebra, Random, Printf, StaticArrays, SciMLBase
using MixedEffectDataIntegration: sigma_point_weights
using MixedEffectDataIntegration.ExtrinsicApoptosis: make_lin_p, pa_points, solve_ode_PA, load_pa, idx_p_CD95,
                                                     idx_b_CD95
const outdir, mode = ARGS[1], ARGS[2]
const xi = parse.(Float64, readlines(ARGS[3]))
mkpath(outdir)
const pa = load_pa()                                  # pa.tc = PA time courses 9 and 10
const lbeta, lD = xi[1:24], xi[25:35]
const Dk = [exp(lD[idx_b_CD95[k]]) for k in 1:8]      # variances of the 8 random effects (alpha last)
const grid = collect(0.0:1.0:85.0)
const nt = length(grid)

# raw outputs at points B, n_points x n_t x 6, threaded
function raw_outputs(B, d)
    Y = zeros(length(B), nt, 6)
    Threads.@threads :greedy for j in eachindex(B)
        lin_p = make_lin_p(lbeta, B[j], idx_p_CD95)
        sol = solve_ode_PA(lin_p, d.L, grid)
        (SciMLBase.successful_retcode(sol) && length(sol.u) == nt) || error("solve failed at point $j")
        for (k, u) in enumerate(sol.u)
            Y[j, k, :] .= lin_p[18] .* (u[1] + u[2], u[4], u[3], u[5] + u[6], u[7], u[8])
        end
    end
    Y
end
post(m) = hcat(m[:, 1:4] ./ sum(m[1, 1:4]), m[:, 5:6] ./ sum(m[1, 5:6]))
# combined relative error over the experiments: A, R lists with one array per experiment
relerr(A, R) = sum(sum(abs.(a .- r)) for (a, r) in zip(A, R)) / sum(sum(r) for r in R)
errors(M, C, Mr, Cr) = (relerr(post.(M), post.(Mr)), relerr(C, Cr))
# weighted first and second moment sums of Y: sum w y (n_t x 6) and sum w y y' (n_t x 6 x 6)
function moment_sums(Y, w)
    S1 = dropdims(sum(w .* Y; dims = 1); dims = 1)
    S2 = zeros(nt, 6, 6)
    for t in 1:nt, a in 1:6, b in a:6
        S2[t, a, b] = S2[t, b, a] = sum(w[j] * Y[j, t, a] * Y[j, t, b] for j in axes(Y, 1))
    end
    S1, S2
end
outer(m) = [m[t, a] * m[t, b] for t in 1:nt, a in 1:6, b in 1:6]
write_arr(f, A) = open(io -> foreach(x -> println(io, x), vec(A)), joinpath(outdir, f), "w")
read_arr(f, dims) = reshape(parse.(Float64, readlines(joinpath(outdir, f))), dims)

gh(n) = (F = eigen(SymTridiagonal(zeros(n), sqrt.(1.0:n-1))); (F.values, F.vectors[1, :] .^ 2))
function gh3(n)
    x, w = gh(n)
    s = sqrt.(Dk)
    B = vec([SVector(s[1] * x[i], s[2] * x[j], s[3] * x[k], 0, 0, 0, 0, 0)
             for i in 1:n, j in 1:n, k in 1:n])
    B, vec([w[i] * w[j] * w[k] for i in 1:n, j in 1:n, k in 1:n])
end
# GH moments: the 3-D grid sums times E[e^b_V], E[e^2b_V] and E[e^b_BID0], E[e^2b_BID0] (BID, tBID columns)
function gh_moments(n, d)
    B, W = gh3(n)
    S1, S2 = moment_sums(raw_outputs(B, d), W)
    fV, gV, fB, gB = exp(Dk[7] / 2), exp(2Dk[7]), exp(Dk[4] / 2), exp(2Dk[4])
    m = fV .* S1 .* [1 1 1 1 fB fB]
    g(a, b) = a > 4 && b > 4 ? gB : (a > 4 || b > 4 ? fB : 1.0)
    m, [gV * g(a, b) * S2[t, a, b] for t in 1:nt, a in 1:6, b in 1:6] .- outer(m)
end

if mode == "gh"
    t0 = time()
    ref = [gh_moments(24, d) for d in pa.tc]
    Mr, Cr = first.(ref), last.(ref)
    for (e, (m, C)) in zip((9, 10), ref)
        write_arr("reference_mean_$e.txt", m)
        write_arr("reference_covariance_$e.txt", C)
    end
    io = open(joinpath(outdir, "errors_gauss_hermite_sigma_points.csv"), "w")
    println(io, "model,method,n_sim,set,err_mean,err_var")
    for n in [2:8; 20]
        res = [gh_moments(n, d) for d in pa.tc]
        local em, ev = errors(first.(res), last.(res), Mr, Cr)
        println(io, "apoptosis,", n == 20 ? "gh_check" : "gh", ",$(n^3),0,$em,$ev")
        @printf("gh n %2d  %.1f s\n", n, time() - t0)
        flush(stdout)
    end
    # 15 sigma points, covariance weight of the centre point plus 1 - alpha^2 + beta
    wm = sigma_point_weights(7)
    wc = [wm[1] + (1 - 0.7^2 + 2); wm[2:end]]
    B = first.(pa_points(lD, idx_b_CD95, :sigma_points, 0))
    M, C = Matrix{Float64}[], Array{Float64, 3}[]
    for d in pa.tc
        Y = raw_outputs(B, d)
        m = moment_sums(Y, wm)[1]
        # sum_j wc_j (y_j - m)(y_j - m)' = S2(wc) - m S1(wc)' - S1(wc) m' + sum(wc) m m'
        S1c, S2c = moment_sums(Y, wc)
        push!(M, m)
        push!(C, [S2c[t, a, b] - m[t, a] * S1c[t, b] - S1c[t, a] * m[t, b] + sum(wc) * m[t, a] * m[t, b]
                  for t in 1:nt, a in 1:6, b in 1:6])
    end
    em, ev = errors(M, C, Mr, Cr)
    println(io, "apoptosis,sp,15,0,$em,$ev")
    close(io)
    @printf("done %.1f s\n", time() - t0)
elseif mode == "mc"
    N, sets, seed = parse.(Int, ARGS[4:6])
    Mr = [read_arr("reference_mean_$e.txt", (nt, 6)) for e in (9, 10)]
    Cr = [read_arr("reference_covariance_$e.txt", (nt, 6, 6)) for e in (9, 10)]
    rng = Xoshiro(seed)
    s = sqrt.(Dk[1:7])
    chunk = min(N, 10000)
    io = open(joinpath(outdir, "errors_monte_carlo_$(N)_$seed.csv"), "w")
    println(io, "model,method,n_sim,set,err_mean,err_var")
    for k in 1:sets
        t = time()
        local B = [SVector{8, Float64}((s .* randn(rng, 7))..., 0.0) for _ in 1:N]
        local M, C = Matrix{Float64}[], Array{Float64, 3}[]
        for d in pa.tc
            S1, S2 = zeros(nt, 6), zeros(nt, 6, 6)
            for r in Iterators.partition(1:N, chunk)       # chunks keep the output arrays small
                s1, s2 = moment_sums(raw_outputs(B[r], d), ones(length(r)))
                S1 .+= s1
                S2 .+= s2
            end
            m = S1 ./ N
            push!(M, m)
            push!(C, (S2 .- N .* outer(m)) ./ (N - 1))
        end
        local em, ev = errors(M, C, Mr, Cr)
        println(io, "apoptosis,mc,$N,$(seed * 1000 + k),$em,$ev")
        flush(io)
        @printf("N %d set %d  %.1f s\n", N, k, time() - t)
        flush(stdout)
    end
    close(io)
end
