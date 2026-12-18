# Synthetic datasets of the conversion simulation study at the parameters log_xi (default log_xi_true).
# Times ts = 0:0.4:2.8.
#   SCTL: n_sctl cells with (log k1, log k2, log tau) ~ N(beta, D). Measurements s x2(t) + N(0, 0.06^2). Event time
#         = first upward crossing of s x2 over x1(0) tau (closed form) + N(0, 0.06^2), capped at 3, and 3 if x2 does
#         not cross upwards before 3. The event noise is drawn independently of the measurement noise.
#   PA:   mean over n_pa cells (log k1, log k2) ~ N(beta, D) of x2(t) + N(0, 0.06^2), plus N(0, 0.03^2). sigma 0.03.
#   SCSH: n_scsh = 10^4 further cells of x2(t) + N(0, 0.06^2) per time point, binned into a 64 bin histogram over
#         mean +- 5 standard deviations of the sample. A Normal (mean, sigma, count scale) is fitted to the counts by
#         Poisson negative log-likelihood with exact bin probabilities (histogram_variance).
#         C = sigma_hat^2 + N(0, 0.001^2), se_C = standard error of sigma_hat^2. The cells are an independent set
#         with their own random number stream.
# The cells of PA and SCSH carry the measurement noise N(0, 0.06^2).
# Order of the draws from Xoshiro(seed): per SCTL cell its 3 random effects, its measurement noises, its event noise,
# then per PA cell its 2 random effects and measurement noises, the PA noise. The SCSH cells and noise come from
# a second stream Xoshiro(scsh_stream(seed)), so the SCTL and PA draws do not depend on the SCSH design.
# noise_factor scales the three noise standard deviations together (sd, sigma_pa, sigma_scsh). The likelihood then
# needs the same factor (sctl_long(...; sd), scsh_data(...; sigma, noise_sd), pa.csv carries sigma_m). The same seed
# gives the same standard normal draws at every factor.
# Returns the tables of sctl.csv, sctl_events.csv, pa.csv and scsh.csv (load_sctl, sctl_long, pa_data, scsh_data).

const t_event_cap = 3.0    # end of the experiment, event time without crossing

# First upward crossing of x2 over thr = k1 / (k1 + k2) tau / s, Inf if x2 does not cross upwards.
function event_time(k1, k2, s, tau)
    thr = k1 / (k1 + k2) * tau / s
    (k2 / (k1 + k2) < thr < k1 / (k1 + k2)) || return Inf
    -log((k1 - thr * (k1 + k2)) / (k1 - k2)) / (k1 + k2)
end

function simulate_data(seed; log_xi = log_xi_true, ts = collect(0:0.4:2.8), n_sctl = 30, n_pa = 100,
                       n_scsh = 10^4, noise_factor = 1.0, sd = 0.06 * noise_factor,
                       sigma_pa = 0.03 * noise_factor, sigma_scsh = 0.001 * noise_factor)
    rng = Xoshiro(seed)
    k1, k2, s, tau = exp.(log_xi[1:4])
    sd_b = sqrt.(exp.(log_xi[5:7]))
    sctl = DataFrame(cell = Int[], time = Float64[], x2 = Float64[])
    events = DataFrame(cell = Int[], T = Float64[])
    for cell in 1:n_sctl
        b = sd_b .* randn(rng, 3)
        k1_i, k2_i, tau_i = k1 * exp(b[1]), k2 * exp(b[2]), tau * exp(b[3])
        for t in ts
            push!(sctl, (cell, t, s * x2_closed_form(k1_i, k2_i, t) + sd * randn(rng)))
        end
        t_event, noise = event_time(k1_i, k2_i, s, tau_i), sd * randn(rng)
        push!(events, (cell, t_event < t_event_cap ? min(t_event + noise, t_event_cap) : t_event_cap))
    end
    # n x length(ts) matrix of x2 + noise of n cells with random effects on k1 and k2, drawn from rng
    cells(n, rng = rng) = reduce(vcat, map(1:n) do _
        b = sd_b[1:2] .* randn(rng, 2)
        permutedims([x2_closed_form(k1 * exp(b[1]), k2 * exp(b[2]), t) + sd * randn(rng) for t in ts])
    end)
    Xp = cells(n_pa)
    pa = vec(sum(Xp; dims = 1)) ./ n_pa .+ sigma_pa .* randn(rng, length(ts))
    rng_scsh = Xoshiro(scsh_stream(seed))
    hist = [histogram_variance(c) for c in eachcol(cells(n_scsh, rng_scsh))]
    scsh = first.(hist) .+ sigma_scsh .* randn(rng_scsh, length(ts))
    (sctl = sctl, events = events,
     pa = DataFrame(time = ts, m = pa, sigma_m = fill(sigma_pa, length(ts)), se_m = sampling_se(Xp).se_mean),
     scsh = DataFrame(time = ts, C = scsh, se_C = last.(hist)))
end

scsh_stream(seed) = UInt64(seed) ⊻ 0x5c5b5d4e9f3a1b27

# Histogram estimate of the variance of the values x (the narrow Normal component of a flow cytometry fit).
# nbins counts over mean +- 5 standard deviations of x, Normal(mu, sigma) with count scale N fitted by Poisson negative log-likelihood
# sum(Lambda - n log Lambda), Lambda_b = N (Phi(upper) - Phi(lower)) (exact bin probability, not density times bin
# width). Standard error of sigma from the inverse Hessian (parameters mu, log sigma, log N, delta method), of sigma^2
# 2 sigma times that. Returns (sigma_hat^2, standard error of sigma_hat^2). A broad component could be added to Lambda.
function histogram_variance(x; nbins = 64)
    m = sum(x) / length(x)
    s = sqrt(sum(abs2, x .- m) / (length(x) - 1))
    edges = range(m - 5s, m + 5s; length = nbins + 1)
    n = zeros(nbins)
    for v in x
        b = floor(Int, (v - edges[1]) / step(edges)) + 1
        1 <= b <= nbins && (n[b] += 1)
    end
    function nll(q)
        cdf_edges = cdf.(Normal(q[1], exp(q[2])), edges)
        Lambda = exp(q[3]) .* diff(cdf_edges)
        sum(Lambda .- n .* log.(Lambda))
    end
    q = [m, log(s), log(sum(n))]
    for _ in 1:50
        g, H = ForwardDiff.gradient(nll, q), ForwardDiff.hessian(nll, q)
        dq, t = -(H \ g), 1.0
        while !(nll(q .+ t .* dq) <= nll(q)) && t > 1e-8
            t /= 2
        end
        q .+= t .* dq
        maximum(abs, t .* dq) < 1e-10 && break
    end
    sigma = exp(q[2])
    se_sigma = sigma * sqrt(inv(ForwardDiff.hessian(nll, q))[2, 2])
    (sigma^2, 2sigma * se_sigma)
end

# Sampling standard errors per column (time point) of the n x T matrix X of cell values: of the sample
# mean s / sqrt(n), and of the sample variance s^2 (divisor n - 1) sqrt((m4 - (n - 3) / (n - 1) s^4) / n) with the
# fourth central sample moment m4 (divisor n).
function sampling_se(X)
    n = size(X, 1)
    m = sum(X; dims = 1) ./ n
    s2 = vec(sum((X .- m) .^ 2; dims = 1)) ./ (n - 1)
    m4 = vec(sum((X .- m) .^ 4; dims = 1)) ./ n
    (se_mean = sqrt.(s2 ./ n), se_variance = sqrt.((m4 .- (n - 3) / (n - 1) .* s2 .^ 2) ./ n))
end

# Writes a dataset of simulate_data as sctl.csv, sctl_events.csv, pa.csv and scsh.csv to dir (load_sctl(dir) etc.).
function write_data(dir, data)
    mkpath(dir)
    for (name, table) in pairs(data)
        CSV.write(joinpath(dir, name == :events ? "sctl_events.csv" : "$name.csv"), table)
    end
end
