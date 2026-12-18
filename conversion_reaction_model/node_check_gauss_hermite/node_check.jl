# Gauss-Hermite node check of the conversion moments of x2 (mean and variance of the population-average and snapshot
# data) at the simulation truth k1 = 0.6, k2 = 0.05.
# Closed-form x2, tensor rule over the random effects of k1 and k2 with D1 = D2 = D, PA times 0:0.4:2.8, largest absolute
# error over the 8 times against 80 nodes (80 and 120 nodes agree to 2e-13). gauss_hermite and x2_closed_form are
# copies of the package functions; only the Julia standard library is used.
#   julia node_check.jl        (from this folder; any directory works, no project needed)
# Writes results/node_errors.csv (D, nodes, error_mean, error_variance) and prints the same table.
using LinearAlgebra, Printf

function gauss_hermite(n)
    F = eigen(SymTridiagonal(zeros(n), sqrt.(1.0:n-1)))
    F.values, F.vectors[1, :] .^ 2
end
x2_closed_form(k1, k2, t) = (k1 + (k2 - k1) * exp(-(k1 + k2) * t)) / (k1 + k2)

const ts = collect(0:0.4:2.8)
function moments(k1, k2, D, n)
    z, w = gauss_hermite(n)
    sd = sqrt(D)
    m, M2 = zeros(length(ts)), zeros(length(ts))
    for i in 1:n, j in 1:n
        x2 = x2_closed_form.(k1 * exp(sd * z[i]), k2 * exp(sd * z[j]), ts)
        m .+= w[i] * w[j] .* x2
        M2 .+= w[i] * w[j] .* x2 .^ 2
    end
    m, M2 .- m .^ 2
end

mkpath(joinpath(@__DIR__, "results"))
k1, k2 = 0.6, 0.05
open(joinpath(@__DIR__, "results", "node_errors.csv"), "w") do io
    println(io, "D,nodes,error_mean,error_variance")
    for D in (0.1, 1.0)
        m_ref, V_ref = moments(k1, k2, D, 80)
        m_120, V_120 = moments(k1, k2, D, 120)
        @printf("D %.1f  80 vs 120 nodes  mean %.1e  var %.1e\n", D,
                maximum(abs.(m_ref .- m_120)), maximum(abs.(V_ref .- V_120)))
        for n in (6, 8, 10, 12, 16)
            m, V = moments(k1, k2, D, n)
            em, eV = maximum(abs.(m .- m_ref)), maximum(abs.(V .- V_ref))
            @printf(io, "%.1f,%d,%.2e,%.2e\n", D, n, em, eV)
            @printf("D %.1f n %2d  mean %.1e  var %.1e\n", D, n, em, eV)
        end
    end
end
