# Synthetic data, read from data/ConversionReaction/ of the package (default dataset: simulated_seed20261019).

const data_dir = normpath(joinpath(@__DIR__, "..", "..", "data", "ConversionReaction"))
const default_dataset_dir = joinpath(data_dir, "simulated_seed20261019")

# True parameters of the synthetic data: k1 = 0.6, k2 = 0.05, s = 2.5, tau = 0.9, variances D = 0.1, chosen so that
# almost all cells have an event before the end of the experiment (0.8 % without an upward crossing before t = 3,
# scored as exact events at 3 by the likelihood).
const log_xi_true = [log(0.6), log(0.05), log(2.5), log(0.9), log(0.1), log(0.1), log(0.1)]

# SCTL data (experiment 1, 30 cells) in NoLimits long format, IDs c01..c30.
# Per cell one row per measurement time with y = s x2. The event time z and the root value rz (observed 0) sit on
# the row at t_end = max(1.2 z, last measurement time), the last measurement row if t_end equals its time.
# w = weight 1/N, N = 30.
# sctl_long takes the tables of sctl.csv (cell, time, x2 = measurement of s x2) and sctl_events.csv (cell, T).
# Column sd = noise standard deviation of the measurement, the event time and the root value (covariate of conversion_model), 0.06 by
# default, sd = 0.06 * noise factor for the simulation study.
load_sctl(dir = default_dataset_dir; sd = 0.06) = sctl_long(CSV.read(joinpath(dir, "sctl.csv"), DataFrame),
                                                 CSV.read(joinpath(dir, "sctl_events.csv"), DataFrame); sd)
function sctl_long(measurements, events; sd = 0.06)
    events = sort(events, :cell)
    rows = NamedTuple[]
    for event in eachrow(events)
        cell_rows = sort(measurements[measurements.cell .== event.cell, :], :time)
        cell = (ID = string("c", lpad(event.cell, 2, '0')), w = 1 / nrow(events), sd = Float64(sd))
        t_end = max(1.2 * event.T, cell_rows.time[end])
        for row in eachrow(cell_rows)
            at_end = row.time == t_end
            push!(rows, (cell..., t = Float64(row.time), y = row.x2, z = at_end ? event.T : missing,
                         rz = at_end ? 0.0 : missing))
        end
        t_end > cell_rows.time[end] && push!(rows, (cell..., t = t_end, y = missing, z = event.T, rz = 0.0))
    end
    DataFrame(rows)
end

# PA data (experiment 4): means y of x2 at ts. SCSH data (experiment 7): variances C of x2 at ts. pa_data and
# scsh_data take the tables of pa.csv (time, m, sigma_m, se_m) and scsh.csv (time, C, se_C). The likelihood standard
# deviations combine the noise added to the moment (sigma_m = f 0.03 for PA, sigma = f 0.001 for SCSH) with the
# sampling standard error of the moment over the cells (se_m, se_C, sampling_se in simulate.jl),
# sqrt(se^2 + noise^2) per time point. noise_sd = measurement standard deviation of a cell, added as noise_sd^2 to the
# model variance (0.06, lin_sigma_noise).
load_pa(file = joinpath(default_dataset_dir, "pa.csv")) = pa_data(CSV.read(file, DataFrame))
pa_data(table) = (ts = Vector{Float64}(table.time), y = Vector{Float64}(table.m),
                  sigma = hypot.(Vector{Float64}(table.sigma_m), table.se_m))
load_scsh(file = joinpath(default_dataset_dir, "scsh.csv"); sigma = 0.001, noise_sd = lin_sigma_noise) =
    scsh_data(CSV.read(file, DataFrame); sigma, noise_sd)
scsh_data(table; sigma = 0.001, noise_sd = lin_sigma_noise) =
    (ts = Vector{Float64}(table.time), C = Vector{Float64}(table.C),
     sigma = hypot.(sigma, Vector{Float64}(table.se_C)), noise_sd = noise_sd)

# Latin hypercube start design of 200 points in the parameter bounds (theta_lb, theta_ub), one start per row, on the
# scale of log_xi.
read_starts(file = joinpath(data_dir, "start_points_200.csv")) = Matrix(CSV.read(file, DataFrame; header = false))
