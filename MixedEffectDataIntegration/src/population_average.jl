# Population means of model outputs over the random effects and the log-likelihood terms of the population-average
# (PA) and snapshot (SCSH) data.
# A model gives the standard deviations sd of its random effects b (an SVector in its own order) and the positions
# idx of the random effects the means integrate over. The other entries of b stay 0. Random effects that enter an
# output only as a log-normal factor are handled by the model, either as the factor returned with the output of a
# point (output_means, output_mean) or in closed form (lognormal_mean).

const half_log_2pi = 0.5 * log(2pi)

# Gauss-Hermite rule for N(0, 1) with n nodes (Golub-Welsch): nodes z and weights w, sum(w) = 1.
function gauss_hermite(n)
    F = eigen(SymTridiagonal(zeros(n), sqrt.(1.0:n-1)))
    F.values, F.vectors[1, :] .^ 2
end

# Weights of the sigma points for n random effects (unscented transform with alpha = 0.7, kappa = 0): lambda = 0.7^2 n - n, weight lambda / (n + lambda) for b = 0, 1 / (2 (n + lambda)) else.
function sigma_point_weights(n)
    lambda = 0.7^2 * n - n
    [lambda / (n + lambda); fill(1 / (2 * (n + lambda)), 2n)]
end

# Points b and weights w of the population means over the entries idx of b.
# :sigma_points  the 2 n + 1 sigma points (n = length(idx)), b = 0 and b = +-sqrt(n + lambda) sd_l e_l.
# :gauss_hermite tensor grid with `nodes` nodes per dimension, weights the products of the 1D weights.
# :monte_carlo   the columns z of `draws` (n x N, standard normal), b = sd .* z, weights 1/N.
function quadrature_points(sd::SVector{d, T}, idx, means; nodes = 6, draws = nothing) where {d, T}
    o = zero(T)
    point(entry) = SVector(ntuple(k -> (l = findfirst(==(k), idx)) === nothing ? o : entry(l, k), Val(d)))
    n = length(idx)
    if means == :sigma_points
        c, w = sqrt(n + (0.7^2 * n - n)), sigma_point_weights(n)
        return map(1:2n+1) do j
            l, sgn = j == 1 ? (0, 0) : (mod1(j - 1, n), j <= 1 + n ? 1 : -1)
            (point((m, k) -> m == l ? sgn * c * sd[k] : o), w[j])
        end
    end
    means == :monte_carlo && return [(point((l, k) -> z[l] * sd[k]), 1 / size(draws, 2)) for z in eachcol(draws)]
    z, w = gauss_hermite(nodes)
    vec([(point((l, k) -> z[I[l]] * sd[k]), foldl(*, (w[I[l]] for l in 1:n)))
         for I in CartesianIndices(ntuple(_ -> nodes, n))])
end

# Time-course means: the sum over the points (b, w) of w * factor * y_t, where f(b) returns the factor and the
# outputs y_t (one SVector per time), or nothing if the point fails. The points are evaluated in parallel and
# summed in their order. Returns the n_time x n_output matrix of eltype T, nothing if a point fails.
function output_means(f, points, T)
    tasks = map(points) do (b, w)
        Threads.@spawn begin
            result = f(b)
            result === nothing ? nothing : [w * result[1] .* y for y in result[2]]
        end
    end
    contributions = fetch.(tasks)
    any(isnothing, contributions) && return nothing
    Y = zeros(T, length(first(contributions)), length(first(first(contributions))))
    for contribution in contributions, (k, y) in enumerate(contribution)
        Y[k, :] .+= y
    end
    Y
end

# Mean without an ODE solve: the sum over the points of w * factor * y, f(b) returns the factor and the SVector y.
output_mean(f, points) = sum(eachindex(points)) do j
    b, w = points[j]
    factor, y = f(b)
    w * factor .* y
end

# Mean of exp(x) for x ~ N(mu, exp(log_D)).
lognormal_mean(mu, log_D) = exp(mu + 0.5 * exp(log_D))

normal_loglik(y, m, sigma) = -sum(@. 0.5 * ((y - m) / sigma)^2 + log(sigma) + half_log_2pi)

# PA log-likelihood. pa.tc are the time-course experiments, pa.t0 the experiments with one time point.
# tc_means(log_xi, experiment; means, nodes, draws) returns the matrix of means (nothing if the ODE solve fails),
# t0_means(log_xi, experiment; means, draws) the vector of means. means = :sigma_points, :gauss_hermite (with
# `nodes` nodes per dimension) or :monte_carlo (with `draws`, one matrix per experiment in the order tc, t0).
const pa_means_options = (:sigma_points, :gauss_hermite, :monte_carlo)
function PA_loglikelihood(tc_means::Function, t0_means::Function, log_xi, pa; means = :gauss_hermite, nodes = 6,
                          draws = nothing)
    means in pa_means_options || error("PA means $means: use one of $pa_means_options")
    n_experiments = length(pa.tc) + length(pa.t0)
    means == :monte_carlo && (draws === nothing || length(draws) != n_experiments) &&
        error("PA means :monte_carlo needs draws, one matrix per experiment ($n_experiments, time courses first)")
    draws_of(i) = draws === nothing ? nothing : draws[i]
    ll_tc = sum(eachindex(pa.tc)) do i
        experiment = pa.tc[i]
        Y = tc_means(log_xi, experiment; means, nodes, draws = draws_of(i))
        Y === nothing ? convert(eltype(log_xi), -Inf) : normal_loglik(Y, experiment.y, experiment.sigma)
    end
    ll_t0 = sum(eachindex(pa.t0)) do i
        experiment = pa.t0[i]
        normal_loglik(t0_means(log_xi, experiment; means, draws = draws_of(length(pa.tc) + i)), experiment.y,
                      experiment.sigma)
    end
    ll_tc + ll_t0
end

# SCSH log-likelihood: each recorded variance C ~ N(model variance, se^2). residual(variance) returns
# (C - model variance) / se of one entry of scsh.
SCSH_loglikelihood(residual::Function, scsh) = sum(scsh) do variance
    -0.5 * residual(variance)^2 - log(variance.se) - half_log_2pi
end
