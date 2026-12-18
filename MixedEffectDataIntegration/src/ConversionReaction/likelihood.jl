# PA and SCSH log-likelihoods of the conversion reaction model, the extra objective of the NoLimits fit.
# Only k1 and k2 vary in PA and SCSH (log-normal random effects with diagonal covariance). The observable is x2
# without the scaling s, tau does not enter (no event).
# Means over (b1, b2) by the rules of the core: means = :gauss_hermite (nodes per dimension), :sigma_points or
# :monte_carlo (draws, 2 x N standard normal). The variance follows the covariance weights of each rule:
#   :gauss_hermite  E[x2^2] - E[x2]^2
#   :monte_carlo    N / (N - 1) (E[x2^2] - E[x2]^2), covariance weight 1 / (N - 1)
#   :sigma_points   E[x2^2] - E[x2]^2 + (1 - alpha^2 + beta) (x2(b = 0) - E[x2])^2, alpha = 0.7, beta = 2

const lin_sigma_noise = 0.06    # measurement standard deviation added to the model variance of SCSH

# Means of x2 and x2^2 at ts over the random effects of k1 and k2, (m, M2), nothing if a point solve fails.
function x2_moments(log_xi, ts; means = :gauss_hermite, nodes = 12, draws = nothing)
    sd = SVector(exp(0.5 * log_xi[5]), exp(0.5 * log_xi[6]), exp(0.5 * log_xi[7]))    # order k1, k2, tau
    points = quadrature_points(sd, (1, 2), means; nodes, draws)
    Y = output_means(points, eltype(sd)) do b
        x2 = solve_x2(exp(log_xi[1] + b[1]), exp(log_xi[2] + b[2]), ts)
        x2 === nothing ? nothing : (one(eltype(sd)), [SVector(x, x^2) for x in x2])
    end
    Y === nothing ? nothing : (Y[:, 1], Y[:, 2])
end

# Mean and variance of x2 at ts (variance without the measurement noise), nothing if a point solve fails.
function x2_mean_variance(log_xi, ts; means = :gauss_hermite, nodes = 12, draws = nothing)
    moments = x2_moments(log_xi, ts; means, nodes, draws)
    moments === nothing && return nothing
    m, M2 = moments
    V = M2 .- m .^ 2
    means == :monte_carlo && (V = V .* (size(draws, 2) / (size(draws, 2) - 1)))
    if means == :sigma_points
        x2_0 = solve_x2(exp(log_xi[1]), exp(log_xi[2]), ts)
        x2_0 === nothing && return nothing
        V = V .+ (1 - 0.7^2 + 2) .* (x2_0 .- m) .^ 2
    end
    m, V
end

# PA: each recorded mean of x2 enters as N(y | m, sigma^2), weight 1. -Inf if a point solve fails.
function PA_loglikelihood(log_xi, pa; means = :gauss_hermite, nodes = 12, draws = nothing)
    moments = x2_moments(log_xi, pa.ts; means, nodes, draws)
    moments === nothing ? convert(eltype(log_xi), -Inf) : normal_loglik(moments[1], pa.y, pa.sigma)
end

# SCSH: each recorded variance enters as N(C | V + noise_sd^2, sigma^2) (noise_sd 0.06, sigma 0.001), weight 1.
# -Inf if a point solve fails.
function SCSH_loglikelihood(log_xi, scsh; means = :gauss_hermite, nodes = 12, draws = nothing)
    moments = x2_mean_variance(log_xi, scsh.ts; means, nodes, draws)
    moments === nothing ? convert(eltype(log_xi), -Inf) :
                          normal_loglik(moments[2] .+ scsh.noise_sd^2, scsh.C, scsh.sigma)
end
