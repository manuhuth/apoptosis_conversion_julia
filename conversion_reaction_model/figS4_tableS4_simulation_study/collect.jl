# Summary of the conversion simulation study over datasets, from the per-task outputs of study.jl in
# <tasks>/noise_<f>/d<ddd>/<scenario>/ (noise factor f, column noise_factor), per noise factor and scenario.
#   julia --project=../../MixedEffectDataIntegration collect.jl [<tasks>]     (default tasks/ next to this script)
# Reads starts.csv, intervals.csv and errors.csv of every task. Writes to results/ next to this script:
#   estimates.csv           per dataset, scenario and parameter the best estimate, standard error, interval, flags (long format)
#   errors.csv              per dataset, scenario and data type the relative prediction error
#   fits.csv                per dataset and scenario: starts ok / error, best objective, starts within 1e-3 of the best,
#                           median time (seconds) per start without the first (compilation)
#   summary_parameters.csv  per noise factor, scenario and parameter (log scale): datasets, bias = mean(xi_hat - true),
#                           RMSE = sqrt(mean((xi_hat - true)^2)), fraction at a bound, coverage of the 95 % Wald
#                           interval over the interior estimates with finite standard error (n_coverage of them)
#   summary_errors.csv      per noise factor, scenario and data type mean, median and quartiles of the prediction errors
#   summary_fits.csv        per noise factor and scenario totals of fits.csv
using CSV, DataFrames
using Statistics: mean, median, quantile

const SCENARIOS = ["SCTL_PA_SCSH", "PA_SCSH", "SCTL_SCSH", "SCTL_PA", "SCTL", "PA", "SCSH"]
tasks = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "tasks")
out = joinpath(@__DIR__, "results")
mkpath(out)
estimates, errors, fits = DataFrame[], DataFrame[], DataFrame[]
for noise in filter(startswith("noise_"), readdir(tasks)), d in filter(startswith("d"), readdir(joinpath(tasks, noise))),
    sc in SCENARIOS
    dir = joinpath(tasks, noise, d, sc)
    f = parse(Float64, noise[7:end])
    isfile(joinpath(dir, "starts.csv")) || continue
    dataset = parse(Int, d[2:end])
    starts = CSV.read(joinpath(dir, "starts.csv"), DataFrame)
    ok = starts[starts.status .== "ok" .&& isfinite.(starts.objective), :]
    F_best = isempty(ok) ? NaN : minimum(ok.objective)
    push!(fits, DataFrame(noise_factor = f, dataset = dataset, scenario = sc, starts = nrow(starts), starts_ok = nrow(ok),
                          starts_error = count(==("error"), starts.status), best_objective = F_best,
                          within_1e3 = count(<=(F_best + 1e-3), ok.objective),
                          median_time_seconds = nrow(starts) > 1 ? median(starts.time_seconds[2:end]) : NaN,
                          intervals = isfile(joinpath(dir, "intervals.csv")),
                          errors = isfile(joinpath(dir, "errors.csv"))))
    isfile(joinpath(dir, "intervals.csv")) &&
        push!(estimates, insertcols!(CSV.read(joinpath(dir, "intervals.csv"), DataFrame), 1, :noise_factor => f, :dataset => dataset,
                                     :scenario => sc))
    isfile(joinpath(dir, "errors.csv")) &&
        push!(errors, insertcols!(CSV.read(joinpath(dir, "errors.csv"), DataFrame), 1, :noise_factor => f, :dataset => dataset,
                                  :scenario => sc))
end
estimates, errors, fits = reduce(vcat, estimates), reduce(vcat, errors), reduce(vcat, fits)
CSV.write(joinpath(out, "estimates.csv"), estimates)
CSV.write(joinpath(out, "errors.csv"), errors)
CSV.write(joinpath(out, "fits.csv"), fits)

covered(e) = e.lower .<= e.true_value .<= e.upper
summary_parameters = combine(groupby(estimates, [:noise_factor, :scenario, :parameter]; sort = false)) do e
    interior = e[.!e.at_bound .&& isfinite.(e.standard_error), :]
    (datasets = nrow(e), true_value = first(e.true_value), bias = mean(e.estimate .- e.true_value),
     rmse = sqrt(mean((e.estimate .- e.true_value) .^ 2)), at_bound = mean(e.at_bound),
     n_coverage = nrow(interior), coverage = isempty(interior) ? NaN : mean(covered(interior)),
     hessian_not_positive_definite = count(!, e.hessian_positive_definite))
end
summary_errors = combine(groupby(errors, [:noise_factor, :scenario, :data]; sort = false)) do e
    (used = first(e.used), datasets = nrow(e), mean = mean(e.relative_error), median = median(e.relative_error),
     q25 = quantile(e.relative_error, 0.25), q75 = quantile(e.relative_error, 0.75))
end
summary_fits = combine(groupby(fits, [:noise_factor, :scenario]; sort = false), :dataset => length => :tasks, :starts_ok => sum => :starts_ok,
                       :starts_error => sum => :starts_error, :within_1e3 => median => :median_within_1e3,
                       :median_time_seconds => median => :median_time_seconds, :intervals => sum => :intervals,
                       :errors => sum => :errors)
CSV.write(joinpath(out, "summary_parameters.csv"), summary_parameters)
CSV.write(joinpath(out, "summary_errors.csv"), summary_errors)
CSV.write(joinpath(out, "summary_fits.csv"), summary_fits)
show(stdout, MIME("text/plain"), summary_fits; allrows = true); println()
show(stdout, MIME("text/plain"), summary_parameters; allrows = true); println()
show(stdout, MIME("text/plain"), summary_errors; allrows = true); println()
