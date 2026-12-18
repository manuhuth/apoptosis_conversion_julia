# Data of the fit, read from data/ExtrinsicApoptosis/ of the package (csv exports of the experimental data).

const data_dir = normpath(joinpath(@__DIR__, "..", "..", "data", "ExtrinsicApoptosis"))

# SCTL data in NoLimits long format, cells ordered by experiment and cell (IDs c001..c160).
# Per cell one row per measurement time (p18, p43, PrERF1, PrNESF2, missing where not measured), then one
# row at t_end = 1.2 z with the volume, the death time z and the root value (observed 0). The last row ends
# the cell's time span at t_end. c = 1 for CD95-HeLa, 0 for wild type. w = weight 1/N_s,
# N_s = number of cells in the cell's experiment.
function load_sctl(dir = data_dir)
    measurements = CSV.read(joinpath(dir, "sctl.csv"), DataFrame)
    events = sort(CSV.read(joinpath(dir, "sctl_events.csv"), DataFrame), [:experiment, :cell])
    rows = NamedTuple[]
    for (i, event) in enumerate(eachrow(events))
        cell_rows = measurements[(measurements.experiment .== event.experiment) .& (measurements.cell .== event.cell), :]
        function value(time, measurand)
            matches = cell_rows.value[(cell_rows.time .== time) .& (cell_rows.measurand .== measurand)]
            isempty(matches) ? missing : only(matches)
        end
        cell = (ID = string("c", lpad(i, 3, '0')), L = event.condition_CD95L,
                c = event.cell_line == "CD95-HeLa" ? 1.0 : 0.0, w = 1 / count(==(event.experiment), events.experiment))
        for time in sort(unique(cell_rows.time[cell_rows.measurand .!= "Volume"]))
            push!(rows, (cell..., t = Float64(time), yp18 = value(time, "p18"), yp43 = value(time, "p43"),
                         yER = value(time, "PrERF1"), yNES = value(time, "PrNESF2"), yV = missing, z = missing,
                         rz = missing))
        end
        push!(rows, (cell..., t = 1.2 * event.event_time, yp18 = missing, yp43 = missing, yER = missing,
                     yNES = missing, yV = only(cell_rows.value[cell_rows.measurand .== "Volume"]),
                     z = event.event_time, rz = 0.0))
    end
    DataFrame(rows)
end

# PA data: tc = the 2 time courses (exp. 9, 10, CD95-HeLa: dose L in nM, times, n_time x 6 means and sigmas),
# t0 = the 2 t = 0 experiments (11 CD95-HeLa, 12 wt-HeLa: index sets of the cell line, 7 means and sigmas).
const pa_tc_measurands = ["p55+DISCp55", "p43", "p30", "p18+p18i", "BID", "tBID"]
const pa_t0_measurands = ["CD95(t_0)", "FADD(t_0)", "p55(t_0)", "BID(t_0)", "PrERmGFP(t_0)", "PrNESmCh(t_0)", "V_c"]

function load_pa(file = joinpath(data_dir, "pa.csv"))
    table = CSV.read(file, DataFrame)
    tc = map([9, 10]) do experiment
        rows = table[table.experiment .== experiment, :]
        n_time = nrow(rows) ÷ 6
        rows.measurand == repeat(pa_tc_measurands, n_time) || error("PA time course $experiment: unexpected measurand order")
        (L = rows.condition_CD95L[1], ts = Float64.(rows.time[1:6:end]),
         y = permutedims(reshape(rows.value, 6, n_time)), sigma = permutedims(reshape(rows.sigma, 6, n_time)))
    end
    t0 = map([11, 12]) do experiment
        rows = table[table.experiment .== experiment, :]
        rows = rows[[findfirst(==(m), rows.measurand) for m in pa_t0_measurands], :]
        is_CD95 = rows.cell_line[1] == "CD95-HeLa"
        (idx_p = is_CD95 ? idx_p_CD95 : idx_p_wt, idx_b = is_CD95 ? idx_b_CD95 : idx_b_wt,
         y = Vector{Float64}(rows.value), sigma = Vector{Float64}(rows.sigma))
    end
    (tc = tc, t0 = t0)
end

# SCSH data (scsh.csv): per recorded variance of log(V X) the position k of X in delta, the variance C and
# its standard error se. X = CD95R0 (of the cell line), FADD0, p55_0, BID0.
function load_scsh(file = joinpath(data_dir, "scsh.csv"))
    position(measurand, cell_line) = measurand == "CD95R" ? (cell_line == "CD95-HeLa" ? 1 : 2) :
                                     Dict("FADD" => 3, "p55" => 4, "BID" => 5)[measurand]
    [(k = position(row.measurand, row.cell_line), C = row.var_log, se = row.se_var_log)
     for row in eachrow(CSV.read(file, DataFrame))]
end

# Start file: 35 values of log_xi (entry 22 = logit(alpha / lin_alpha_max)).
read_start(file) = (x = parse.(Float64, readlines(file)); length(x) == 35 || error("$file: expected 35 values"); x)
