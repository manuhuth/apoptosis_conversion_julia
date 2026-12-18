# Building blocks of a NoLimits fit shared by the models.

# DataModel of the SCTL data in long format (columns ID, t). weighted: each cell enters with its weight in column w
# (1/N_s, N_s = number of cells of its experiment), else all weights are 1. The extra objective has weight 1.
data_model(model, df::DataFrame; weighted) = DataModel(model, df; primary_id = :ID, time_col = :t,
                                                       weights = weighted ? :w : nothing)

# All fixed effects of the models are declared with scale = :log, so the optimizer coordinates theta are the logs of
# the natural parameters, which NoLimits passes to the extra objective, to theta_0_untransformed and to its internals.
# Extra objective of the fit at the natural parameters: -loglikelihood(transform(theta)), with theta their logs,
# loglikelihood the sum of the population-average (PA) and snapshot (SCSH) log-likelihoods of the model and transform
# the map from theta to the model's log_xi.
extra_objective(loglikelihood, transform) = natural -> -loglikelihood(transform(log.(natural)))

# Objective of first-order conditional estimation with interaction (FOCEI) at theta (optimizer coordinates): the value
# at iteration 0 of a fit with the method focei(iterations, callback), after its initial inner multistart. Returns the value and that fit result (its modes).
function focei_objective(datamodel, focei, extra_objective, theta)
    objective = Ref(NaN)
    stop_at_start(state, value) = (objective[] = value; true)
    result = fit_model(datamodel, focei(1, stop_at_start); extra_objective, theta_0_untransformed = exp.(theta),
                       rng = Xoshiro(1))
    objective[], result
end

# Writes parameter_estimate_<name>.txt (estimate), random_effect_modes_<name>.csv (random-effect modes per cell) and trace_<name>.csv (rows of
# iteration, time, objective, log_xi).
function save_result(dir, name; xi_hat, b, trace)
    mkpath(dir)
    csv_line(v) = join(v, ",")
    write(joinpath(dir, "parameter_estimate_$name.txt"), join(xi_hat, "\n") * "\n")
    write(joinpath(dir, "random_effect_modes_$name.csv"), join(csv_line.(b), "\n") * "\n")
    write(joinpath(dir, "trace_$name.csv"),
          join((csv_line([row.iteration; row.time; row.F; row.xi]) for row in trace), "\n") * "\n")
end

# Sandwich covariance H^-1 M H^-1 from the Hessian H (symmetrised here) and the meat M, and its standard errors.
function sandwich_covariance(H, M)
    H_inverse = inv(Symmetric((H .+ H') ./ 2))
    H_inverse * M * H_inverse
end
sandwich_se(H, M) = sqrt.(max.(diag(sandwich_covariance(H, M)), 0.0))
