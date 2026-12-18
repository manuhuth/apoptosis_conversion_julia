# One full bounded objective profile of the conversion model (Figure 6), one task = one profile.
# TASK (0:39, row of data/tasks.csv) selects scenario and parameter. The full grid of data/grids.csv is used, with 1000
# iterations per constrained fit.
# Reads   data/{tasks,grids,scenarios}.csv, ../fits/results/<scenario>/parameter_estimate.txt (optimum), the simulated data
#         of the package.
# Writes  results/profiles/profile_<scenario>_p<k>.csv (selected solution per grid point) and
#         profile_<scenario>_p<k>_attempts.csv (all restarts).
#         Existing files in results/profiles are used as checkpoint: points that pass the quality gate are skipped and the
#         others are retried with further start vectors (checkpoint.jl, restart rounds in the attempts files). The
#         shipped results are the first pass over all 40 tasks followed by two further passes of this script on the same
#         folder. One run on an empty folder gives only the first pass.
# Run (from this folder, one task, 1 thread):
#   TASK=0 julia -t 1 --project=../../MixedEffectDataIntegration profile.jl
# All 40 tasks in parallel: ./run_local.sh profile NPAR
# All fixed-effect constants passed to NoLimits are on the NATURAL scale.
using MixedEffectDataIntegration
using NoLimits: set_solver_config, get_params, fit_model, FOCEI, NewtonInner,
                FisherInformationCurvature, AcceptedWarmStarts
using InteriorPointBFGS: IPBFGS, ipbfgs
using OrdinaryDiffEq: Tsit5
using ComponentArrays: ComponentArray, getaxes
using ForwardDiff: gradient
using Random: Xoshiro
using CSV, DataFrames

const M = MixedEffectDataIntegration.ConversionReaction
const ROOT = @__DIR__
include(joinpath(@__DIR__,"checkpoint.jl"))
const OUT = joinpath(ROOT,"results","profiles")
const TASK = parse(Int,get(ENV,"TASK","0"))
task = CSV.read(joinpath(ROOT,"data","tasks.csv"),DataFrame)[TASK+1,:]
const SCENARIO = String(task.scenario)
const PARAMETER = Int(task.parameter)
const ITERATIONS = 1000
const DATA = split(SCENARIO,"_")
const HAS_SCTL = "SCTL" in DATA
const STARTED = time()
mkpath(OUT)
const LOG = joinpath(OUT,"profile_$(SCENARIO)_p$PARAMETER")
const OUTPUT_FILE = LOG*".csv"
const GRID = CSV.read(joinpath(ROOT,"data","grids.csv"),DataFrame)
const OPTIMUM = parse.(Float64,readlines(joinpath(ROOT,"..","fits","results",SCENARIO,"parameter_estimate.txt")))
const LOWER,UPPER = M.theta_lb .+ 1e-8,M.theta_ub .- 1e-8
const REFERENCE = only(CSV.read(joinpath(ROOT,"data","scenarios.csv"),DataFrame).reference_objective[
                         CSV.read(joinpath(ROOT,"data","scenarios.csv"),DataFrame).scenario .== SCENARIO])
const DIR = joinpath(M.data_dir,"simulated_seed20261019")
const MODEL = set_solver_config(M.conversion_model();alg=Tsit5(),saveat_mode=:saveat,
                                kwargs=(;abstol=1e-12,reltol=1e-12))
const DM = M.data_model(MODEL;weighted=true,sctl=M.load_sctl(DIR))
const AXES = getaxes(get_params(DM;scale=:untransformed))
const NAMES = propertynames(get_params(DM;scale=:untransformed))
const LB,UB = ComponentArray(M.theta_lb,AXES),ComponentArray(M.theta_ub,AXES)
const EXTRA = "PA" in DATA || "SCSH" in DATA ?
    M.pa_scsh_objective("PA" in DATA ? M.load_pa(joinpath(DIR,"pa.csv")) : nothing,
                         "SCSH" in DATA ? M.load_scsh(joinpath(DIR,"scsh.csv")) : nothing;
                         nodes=12) : nothing

say(s)=(println("[",round(time()-STARTED;digits=1),"s] ",s);flush(stdout))
function method(iterations, callback=nothing)
    options = callback === nothing ? (;maxiters=iterations) : (;maxiters=iterations,callback)
    FOCEI(;optimizer=IPBFGS(),optim_kwargs=options,lb=LB,ub=UB,
          precondition=false,inner_grad_tol=1e-4,multistart_n=0,multistart_k=0,
          inner_optimizer=NewtonInner(;curvature=FisherInformationCurvature(true),
                                      x_abstol=1e-10,maxiters=1000,globalization=:trust_region),
          warm_starts=AcceptedWarmStarts(;multistart_every=10,initial_multistart=true,
                                          refresh=false,seed=0))
end
function evaluate(xi)
    if HAS_SCTL
        # Independent fresh initial inner multistart.
        return M.focei_objective(DM,method,EXTRA,ComponentArray(M.clamp_inside(xi),AXES))[1]
    end
    EXTRA(exp.(xi))
end
function optimize_point(seed, a)
    xi = M.clamp_inside(seed);xi[PARAMETER]=a
    if HAS_SCTL
        active = setdiff(collect(1:7),[PARAMETER])
        # constants are natural-scale values; the optimizer scale remains logarithmic.
        constants = NamedTuple{(NAMES[PARAMETER],)}((exp(a),))
        fit = fit_model(DM,method(ITERATIONS);extra_objective=EXTRA,constants,
                        theta_0_untransformed=ComponentArray(exp.(xi),AXES),rng=Xoshiro(1))
        full = collect(get_params(fit;scale=:transformed))
        raw = fit.result.raw
    else
        active = setdiff([1,2,5,6],[PARAMETER])
        function fulltheta(z)
            full = convert.(eltype(z),xi)
            full[active]=z
            full
        end
        objective(z)=EXTRA(exp.(fulltheta(z)))
        raw = ipbfgs(z->(objective(z),gradient(objective,z)),xi[active],M.theta_lb[active],M.theta_ub[active],
                     IPBFGS(;maxiters=ITERATIONS))
        full=fulltheta(raw.x)
    end
    error_fixed=abs(full[PARAMETER]-a)
    error_fixed<=1e-10 || error("Fixed-coordinate mismatch $error_fixed at $a")
    # The independent endpoint evaluation is reused to compare inner modes (diagnostic only).
    evaluated=M.clamp_inside(full)
    clamp_displacement=maximum(abs.(evaluated-full))
    mode_displacement=NaN;mode_changed=-1
    if HAS_SCTL
        F,fresh_fit=M.focei_objective(DM,method,EXTRA,ComponentArray(evaluated,AXES))
        fitted_modes=M.cell_b(DM,fit,full)
        fresh_modes=M.cell_b(DM,fresh_fit,evaluated)
        differences=[maximum(abs.(fitted_modes[i]-fresh_modes[i])) for i in eachindex(fitted_modes)]
        mode_displacement=maximum(differences)
        # Descriptive count only; it does not enter any acceptance decision.
        mode_changed=count(>(1e-5),differences)
    else
        F=EXTRA(exp.(full))
    end
    isfinite(F) && F<1e9 || error("Nonfinite/infeasible post-fit objective: $F")
    g = collect(raw.g)
    projected = maximum(abs.(raw.x .- clamp.(raw.x .- g,M.theta_lb[active],M.theta_ub[active])))
    mismatch = abs(F-raw.f)
    (xi=full,objective=F,objective_raw=raw.f,gradient_maximum_norm=maximum(abs,g),projected_gradient_maximum_norm=projected,
     stationary=(projected<=1e-3 && mismatch<=1e-3),postfit_mismatch=mismatch,
     function_evaluations=hasproperty(raw,:fevals) ? raw.fevals : -1,status=string(hasproperty(raw,:status) ? raw.status : :unknown),
     iterations=hasproperty(raw,:iterations) ? raw.iterations : -1,error_fixed=error_fixed,
     objective_clamp_displacement_maximum_norm=clamp_displacement,
     inner_mode_displacement_maximum_norm=mode_displacement,inner_modes_changed=mode_changed)
end

function atomic_csv(path, rows)
    CSV.write(path*".partial",DataFrame(rows));mv(path*".partial",path;force=true)
end

function main()
grid = GRID[(GRID.scenario.==SCENARIO).&(GRID.parameter.==PARAMETER),:]
# Center first, then a separate outward continuation in each direction.
center = argmin(abs.(grid.value .- OPTIMUM[PARAMETER]))
order = [center;reverse(findall(grid.value .< grid.value[center]));findall(grid.value .> grid.value[center])]
rows,attempts=load_profile_checkpoint(OUTPUT_FILE,LOG*"_attempts.csv",grid,REFERENCE)
restore_best_candidates!(rows,attempts,PARAMETER,REFERENCE) && atomic_csv(OUTPUT_FILE,sort(rows;by=x->x.point))
saved=profile_checkpoint_index(rows)
if length(rows)==nrow(grid) && all(quality_valid_profile_point,rows)
    say("All profile points already satisfy the quality gate; skipping optimizer work")
    return
end
say("Resuming$(count(quality_valid_profile_point,rows)) quality-valid points and$(length(attempts)) prior attempts")
say("$SCENARIO parameter$PARAMETER, $(length(order)) points, maxiters$ITERATIONS")
F0=evaluate(OPTIMUM)
abs(F0-REFERENCE)<=5e-4 || error("Saved optimum objective mismatch: expected$REFERENCE got$F0")
previous=copy(OPTIMUM);last_side=0
for index in order
    row=grid[index,:];a=Float64(row.value);point_started=time()
    side=sign(a-grid.value[center])
    side!=last_side && (previous=copy(OPTIMUM))
    last_side=side
    if haskey(saved,Int(row.point)) && quality_valid_profile_point(saved[Int(row.point)])
        previous=[Float64(getproperty(saved[Int(row.point)],Symbol("xi_",j))) for j in 1:7]
        continue
    end
    # Every unresolved point is retried, including finite nonstationary points.
    # Keep its lowest recorded objective; a higher passing restart does not
    # replace an unresolved lower candidate.
    best,best_label=lowest_recorded_candidate(attempts,Int(row.point),a,PARAMETER,REFERENCE)
    seeds=retry_seeds(rows,attempts,Int(row.point),a,PARAMETER,previous,OPTIMUM,SCENARIO,REFERENCE)
    prior_rounds=[Int(r.restart_round) for r in attempts if Int(r.point)==Int(row.point)]
    restart_round=isempty(prior_rounds) ? 0 : maximum(prior_rounds)+1
    filter!(prior->Int(prior.point)!=Int(row.point),rows)
    tried=Set{Tuple}();attempt_count=0
    for (label,seed) in seeds
        seed[PARAMETER]=a
        key=Tuple(seed);key in tried && continue;push!(tried,key);attempt_count+=1
        begin_time=time()
        try
            timing=@timed optimize_point(seed,a)
            candidate=(;timing.value...,compile_seconds=hasproperty(timing,:compile_time) ? timing.compile_time : NaN,
                       recompile_seconds=hasproperty(timing,:recompile_time) ? timing.recompile_time : NaN,garbage_collection_seconds=timing.gctime)
            push!(attempts,normalize_attempt((;point=Int(row.point),value=a,seed=label,objective=candidate.objective,
                            status=candidate.status,iterations=candidate.iterations,function_evaluations=candidate.function_evaluations,
                            gradient_maximum_norm=candidate.gradient_maximum_norm,projected_gradient_maximum_norm=candidate.projected_gradient_maximum_norm,
                            stationary=candidate.stationary,objective_raw=candidate.objective_raw,postfit_mismatch=candidate.postfit_mismatch,
                            seconds=time()-begin_time,compile_seconds=candidate.compile_seconds,recompile_seconds=candidate.recompile_seconds,garbage_collection_seconds=candidate.garbage_collection_seconds,
                            error="",(Symbol("xi_",j)=>candidate.xi[j] for j in 1:7)...,
                            restart_round,objective_clamp_displacement_maximum_norm=candidate.objective_clamp_displacement_maximum_norm,
                            inner_mode_displacement_maximum_norm=candidate.inner_mode_displacement_maximum_norm,
                            inner_modes_changed=candidate.inner_modes_changed,
                            (Symbol("initial_xi_",j)=>seed[j] for j in 1:7)...)))
            if prefer_candidate(candidate,best,REFERENCE)
                best=candidate;best_label=label
            end
        catch error
            msg=replace(sprint(showerror,error),'\n'=>' ')
            push!(attempts,normalize_attempt((;point=Int(row.point),value=a,seed=label,objective=NaN,status="error",iterations=-1,function_evaluations=-1,gradient_maximum_norm=NaN,projected_gradient_maximum_norm=NaN,
                            stationary=false,objective_raw=NaN,postfit_mismatch=NaN,seconds=time()-begin_time,compile_seconds=NaN,recompile_seconds=NaN,garbage_collection_seconds=NaN,error=msg,(Symbol("xi_",j)=>NaN for j in 1:7)...,
                            restart_round,(Symbol("initial_xi_",j)=>seed[j] for j in 1:7)...)))
            say("point$(row.point) $label ERROR $msg")
        end
        atomic_csv(LOG*"_attempts.csv",attempts)
    end
    if best===nothing
        push!(rows,(;point=Int(row.point),value=a,objective=NaN,reference_objective=REFERENCE,R=NaN,status="failed",
                    attempts=count(r->Int(r.point)==Int(row.point),attempts),selected_seed=best_label,seconds=time()-point_started,
                    optimized_parameter_error=NaN,stationary=false,projected_gradient_maximum_norm=NaN,
                    gradient_maximum_norm=NaN,postfit_mismatch=NaN,function_evaluations=-1,iterations=-1,(Symbol("xi_",j)=>NaN for j in 1:7)...))
    else
        # Continuation uses a quality-valid solution; rejected endpoints are still
        # explicit saved-candidate seeds at their own coordinates.
        quality_valid_candidate(best,REFERENCE) && (previous=best.xi)
        push!(rows,(;point=Int(row.point),value=a,objective=best.objective,reference_objective=REFERENCE,
                    R=exp(clamp(REFERENCE-best.objective,-745.,700.)),status=best.status,
                    attempts=count(r->Int(r.point)==Int(row.point),attempts),
                    selected_seed=best_label,seconds=time()-point_started,
                    optimized_parameter_error=best.error_fixed,stationary=best.stationary,
                    projected_gradient_maximum_norm=best.projected_gradient_maximum_norm,gradient_maximum_norm=best.gradient_maximum_norm,
                    postfit_mismatch=best.postfit_mismatch,function_evaluations=best.function_evaluations,iterations=best.iterations,(Symbol("xi_",j)=>best.xi[j] for j in 1:7)...))
        best.objective<REFERENCE-1e-4 && say("WARNING profile is below reference by $(REFERENCE-best.objective)")
    end
    atomic_csv(LOG*"_attempts.csv",attempts);atomic_csv(OUTPUT_FILE,sort(rows;by=x->x.point))
    saved[Int(row.point)]=rows[end]
    say("point$(row.point) a=$a F=$(rows[end].objective), new attempts$attempt_count, quality-valid$(quality_valid_profile_point(rows[end]))")
end
failed=count(r->!recorded_profile_point(r),rows)
not_stationary=count(r->!coalesce(r.stationary,false),rows)
below_reference=count(r->isfinite(r.objective) && r.objective<REFERENCE-1e-4,rows)
say("Finished in$(round(time()-STARTED;digits=1))s, $failed failed,$not_stationary nonstationary,$below_reference below-reference points")

end
main()
