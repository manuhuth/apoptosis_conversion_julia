# Prediction exports for Figure 5 and Figure S5, evaluated at the saved best fit of one data combination. No optimization.
#
# Reads    ../fits/results/<scenario>/parameter_estimate.txt (and random_effect_modes.csv: modes per cell, not for pa_scsh), data/scenarios.csv,
#          ../../MixedEffectDataIntegration/data/ExtrinsicApoptosis (data)
# Writes   results/<scenario>/population_draws.csv (every prior draw), population_quantiles.csv (bands), pa.csv, scsh.csv,
#          conditional_points.csv (not for pa_scsh) and, for scenario all, figS5_curves.csv (curves of Figure S5)
# Run      (from this folder; scenario is one of all, pa_scsh, sctl_scsh, sctl_pa, cd95; run_local.sh runs all five)
#   julia -t 8 --project=../../MixedEffectDataIntegration export_predictions.jl all
# Setting: exactly 1000 independent eight-dimensional prior draws for each of the two displayed conditions
# (experiments 1 and 5) and each of the five estimates, 10,000 draws in total (standard normal draws Xoshiro(SEED + experiment),
# paired across estimates). Multithreaded over draws and cells.
using MixedEffectDataIntegration
using CSV, DataFrames, Random, Statistics

const M = MixedEffectDataIntegration.ExtrinsicApoptosis
const SCENARIO = length(ARGS) >= 1 ? ARGS[1] : error("usage: export_predictions.jl SCENARIO (all, pa_scsh, sctl_scsh, sctl_pa or cd95)")
const FITS = joinpath(@__DIR__, "..", "fits", "results", SCENARIO)
const OUT = joinpath(@__DIR__, "results", SCENARIO)
const N_DRAWS = 1000
const SEED = 20261030
const QUANTILES = [0.05, 0.125, 0.20, 0.50, 0.80, 0.875, 0.95]
const LABELS = ("p18", "p43", "PrERF1", "PrNESF2")
const SD = Dict("p18"=>0.001, "p43"=>0.005, "PrERF1"=>3.0, "PrNESF2"=>5.0, "Volume"=>300.0)
mkpath(OUT)
scenarios = CSV.read(joinpath(@__DIR__, "data", "scenarios.csv"), DataFrame)
spec = only(eachrow(scenarios[scenarios.scenario .== SCENARIO, :]))
included = Set(parse.(Int, split(spec.included_experiments, ',')))
xi = M.read_start(joinpath(FITS, "parameter_estimate.txt"))
events = sort(CSV.read(joinpath(M.data_dir, "sctl_events.csv"), DataFrame), [:experiment, :cell])
events.global_cell = collect(1:nrow(events))
observed = CSV.read(joinpath(M.data_dir, "sctl.csv"), DataFrame)
println("scenario=$SCENARIO start=$(spec.best_start) draws=$N_DRAWS threads=$(Threads.nthreads())")
flush(stdout)

# Every draw is retained, including right-censored event times and any error.
# Common standard-normal draws across scenarios make their simulation noise paired.
quantile_rows, draw_rows, failure_rows = NamedTuple[], NamedTuple[], NamedTuple[]
for experiment in (1, 5)
    design = observed[observed.experiment .== experiment, :]
    erow = first(eachrow(events[events.experiment .== experiment, :]))
    idx_p, idx_b = experiment == 1 ? (M.idx_p_CD95, M.idx_b_CD95) : (M.idx_p_wt, M.idx_b_wt)
    ts = collect(range(0.0, maximum(design.time), length=121))
    z = randn(Xoshiro(SEED + experiment), 8, N_DRAWS)
    bs = exp.(0.5 .* xi[24 .+ collect(idx_b)]) .* z
    ys = Array{Float64}(undef, 4, length(ts), N_DRAWS)
    tc = fill(NaN, N_DRAWS); crossed = fill(false, N_DRAWS)
    failures = fill("", N_DRAWS)
    Threads.@threads :greedy for draw in 1:N_DRAWS
        try
            lin_p = M.make_lin_p(view(xi, 1:24), view(bs, :, draw), idx_p)
            ys[:, :, draw] = M.sctl_means(lin_p, erow.condition_CD95L, ts)
            tc[draw], crossed[draw] = M.death_time(lin_p, erow.condition_CD95L)
            all(isfinite, view(ys, :, :, draw)) || error("non-finite trajectory")
        catch err
            failures[draw] = sprint(showerror, err)
        end
    end
    identified = SCENARIO != "pa_scsh" && !(SCENARIO == "cd95" && experiment == 5)
    for draw in 1:N_DRAWS
        push!(draw_rows, (; scenario=SCENARIO, experiment, cell_line=erow.cell_line,
            L=erow.condition_CD95L, draw, seed=SEED+experiment, identified,
            event_time=tc[draw], crossed=crossed[draw], failed=!isempty(failures[draw]),
            (Symbol("b$j")=>bs[j,draw] for j in 1:8)...))
        isempty(failures[draw]) || push!(failure_rows, (; scenario=SCENARIO, experiment, draw, error=failures[draw]))
    end
    if all(isempty, failures)
        for (j,t) in enumerate(ts), m in 1:4, q in QUANTILES
            push!(quantile_rows, (; scenario=SCENARIO, experiment, cell_line=erow.cell_line,
                L=erow.condition_CD95L, time=t, observable=LABELS[m], quantile=q,
                value=quantile(view(ys,m,j,:),q), identified))
        end
    end
end
CSV.write(joinpath(OUT,"population_draws.csv"), DataFrame(draw_rows))
if !isempty(failure_rows)
    CSV.write(joinpath(OUT,"failures.csv"),DataFrame(failure_rows))
    error("$(length(failure_rows)) failed draws; no bands or completion marker accepted")
end
CSV.write(joinpath(OUT,"population_quantiles.csv"), DataFrame(quantile_rows))

# Population-average (PA) predictions use the same Gauss-Hermite rule with 6 nodes as the fit; t0 and single-cell snapshot (SCSH) means are exact.
pa = M.load_pa(); pa_table=CSV.read(joinpath(M.data_dir,"pa.csv"),DataFrame)
pa_rows=NamedTuple[]
for (j,e) in enumerate((9,10))
    ex=pa.tc[j]
    ts=sort(unique(vcat(ex.ts,collect(range(0.0,maximum(ex.ts),length=121)))))
    mu=M.PA_tc_means(xi,(;L=ex.L,ts);means=:gauss_hermite,nodes=6)
    mu===nothing && error("PA Gauss-Hermite evaluation failed")
    measured=pa_table[pa_table.experiment .== e,:]
    for (k,t) in enumerate(ts), (m,name) in enumerate(M.pa_tc_measurands)
        row=measured[(measured.time .== t).&(measured.measurand .== name),:]
        push!(pa_rows,(;scenario=SCENARIO,experiment=e,cell_line="CD95-HeLa",time=t,
            observable=name,model=mu[k,m],data=nrow(row)==1 ? row.value[1] : NaN,
            sigma=nrow(row)==1 ? row.sigma[1] : NaN,fitted=e in included,identified=true))
    end
end
for (j,e) in enumerate((11,12))
    mu=M.PA_t0_means(xi,pa.t0[j];means=:gauss_hermite)
    measured=pa_table[pa_table.experiment .== e,:]
    for (m,name) in enumerate(M.pa_t0_measurands)
        row=only(eachrow(measured[measured.measurand .== name,:]))
        identified=!(SCENARIO=="cd95" && e==12 && m in (1,5,6))
        push!(pa_rows,(;scenario=SCENARIO,experiment=e,cell_line=row.cell_line,time=0.0,
            observable=name,model=mu[m],data=row.value,sigma=row.sigma,
            fitted=e in included,identified))
    end
end
CSV.write(joinpath(OUT,"pa.csv"),DataFrame(pa_rows))
scsh=CSV.read(joinpath(M.data_dir,"scsh.csv"),DataFrame)
scsh.model=[exp(xi[24+r.k])+exp(xi[34]) for r in M.load_scsh()]
scsh.fitted=[e in included for e in scsh.experiment]
CSV.write(joinpath(OUT,"scsh.csv"),scsh)

# Conditional-mode fits use the stored modes, never post-hoc fits to held-out cells.
# Figure S5 retains all 160 cells. Dense curves are a display interpolation of those modes.
cell_rows,curve_rows=NamedTuple[],NamedTuple[]
if SCENARIO != "pa_scsh"
    chosen=events[in.(events.experiment,Ref(included)),:]
    bs=Matrix(CSV.read(joinpath(FITS,"random_effect_modes.csv"),DataFrame;header=false))
    size(bs)==(nrow(chosen),8) || error("stored modes do not match selected cells")
    percell=Vector{Vector{NamedTuple}}(undef,nrow(chosen))
    curves=Vector{Vector{NamedTuple}}(undef,nrow(chosen))
    Threads.@threads :greedy for j in 1:nrow(chosen)
        e=chosen[j,:]
        raw=observed[(observed.experiment .== e.experiment).&(observed.cell .== e.cell),:]
        stamps=sort(unique(raw.time[raw.measurand .!= "Volume"]))
        ts=SCENARIO=="all" ? sort(unique(vcat(stamps,collect(range(0.0,1.2*e.event_time,length=121))))) : stamps
        idx=e.cell_line=="CD95-HeLa" ? M.idx_p_CD95 : M.idx_p_wt
        lin_p=M.make_lin_p(view(xi,1:24),view(bs,j,:),idx)
        mu=M.sctl_means(lin_p,e.condition_CD95L,ts)
        tc,crossed=M.death_time(lin_p,e.condition_CD95L)
        # NoLimits crossing_time returns the cell t_end if no crossing is observed.
        tc=min(tc,1.2*e.event_time)
        rows=NamedTuple[]
        for r in eachrow(raw)
            m=findfirst(==(r.measurand),LABELS)
            pred=r.measurand=="Volume" ? lin_p[18] : mu[m,findfirst(==(r.time),ts)]
            push!(rows,(;scenario=SCENARIO,global_cell=e.global_cell,experiment=e.experiment,
                cell=e.cell,cell_line=e.cell_line,L=e.condition_CD95L,time=r.time,
                observable=r.measurand,data=r.value,model=pred,sigma=SD[r.measurand],fitted=true))
        end
        push!(rows,(;scenario=SCENARIO,global_cell=e.global_cell,experiment=e.experiment,
            cell=e.cell,cell_line=e.cell_line,L=e.condition_CD95L,time=e.event_time,
            observable="death",data=e.event_time,model=tc,sigma=5.0,fitted=true))
        percell[j]=rows
        curves[j]=SCENARIO=="all" ? [(;global_cell=e.global_cell,experiment=e.experiment,
            cell=e.cell,cell_line=e.cell_line,L=e.condition_CD95L,time=t,
            observable=LABELS[m],model=mu[m,k]) for (k,t) in enumerate(ts) for m in 1:4] : NamedTuple[]
    end
    append!(cell_rows,Iterators.flatten(percell));append!(curve_rows,Iterators.flatten(curves))
    CSV.write(joinpath(OUT,"conditional_points.csv"),DataFrame(cell_rows))
    SCENARIO=="all" && CSV.write(joinpath(OUT,"figS5_curves.csv"),DataFrame(curve_rows))
end
println("COMPLETE $SCENARIO $OUT")
