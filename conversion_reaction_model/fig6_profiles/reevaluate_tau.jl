# Re-evaluation of the four SCTL log_tau profiles (SCENARIO in SCTL_PA_SCSH, SCTL_SCSH, SCTL_PA, SCTL).
# At the stored optimized vector of every point, the weighted objective is evaluated twice with the settings of
# profile.jl: once with the default inner multistart (fresh, as in profile.jl) and once with a larger inner multistart
# (large multistart: 400 draws, 12 local optimizations, u_min 1e-6, d_min 0.5, seed 7). No optimization.
# For each evaluation the smallest |log(thr_i / x2_i(0))| over the cells at the returned modes is recorded
# (0 means a cell sits on the event switch of model.jl).
# Reads   results/profiles/profile_<SCENARIO>_p4.csv (output of profile.jl), the simulated data of the package.
# Writes  results/tau_reevaluation/reevaluation_<SCENARIO>_p4.csv (read by analyse_profile_checks.py, see tau_corrections.py).
# Run (from this folder, 1 thread):
#   SCENARIO=SCTL julia -t 1 --project=../../MixedEffectDataIntegration reevaluate_tau.jl
# All four scenarios: ./run_local.sh reevaluate
using MixedEffectDataIntegration
using NoLimits: set_solver_config, get_params, FOCEI, NewtonInner, FisherInformationCurvature, AcceptedWarmStarts
using InteriorPointBFGS: IPBFGS
using OrdinaryDiffEq: Tsit5
using ComponentArrays: ComponentArray, getaxes
using CSV, DataFrames, Printf
const M = MixedEffectDataIntegration.ConversionReaction
const STUDY = @__DIR__
const OUT = joinpath(STUDY,"results","tau_reevaluation")
mkpath(OUT)
const SCENARIO = ENV["SCENARIO"]
SCENARIO in ("SCTL_PA_SCSH","SCTL_SCSH","SCTL_PA","SCTL") || error("Unknown scenario $SCENARIO")
const DATA = split(SCENARIO,"_")
const DIR = joinpath(M.data_dir,"simulated_seed20261019")
const MODEL = set_solver_config(M.conversion_model();alg=Tsit5(),saveat_mode=:saveat,kwargs=(;abstol=1e-12,reltol=1e-12))
const DM = M.data_model(MODEL;weighted=true,sctl=M.load_sctl(DIR))
const AXES = getaxes(get_params(DM;scale=:untransformed))
const LB,UB = ComponentArray(M.theta_lb,AXES),ComponentArray(M.theta_ub,AXES)
const EXTRA = "PA" in DATA || "SCSH" in DATA ?
    M.pa_scsh_objective("PA" in DATA ? M.load_pa(joinpath(DIR,"pa.csv")) : nothing,
                         "SCSH" in DATA ? M.load_scsh(joinpath(DIR,"scsh.csv")) : nothing;
                         nodes=12) : nothing
# Same first-order conditional estimation with interaction (FOCEI) settings as method() in profile.jl; only the
# warm-start multistart differs.
focei(ws) = (iterations, callback=nothing) -> FOCEI(;optimizer=IPBFGS(),
    optim_kwargs=callback === nothing ? (;maxiters=iterations) : (;maxiters=iterations,callback),lb=LB,ub=UB,
    precondition=false,inner_grad_tol=1e-4,multistart_n=0,multistart_k=0,
    inner_optimizer=NewtonInner(;curvature=FisherInformationCurvature(true),x_abstol=1e-10,maxiters=1000,globalization=:trust_region),
    warm_starts=ws)
const FRESH = focei(AcceptedWarmStarts(;multistart_every=10,initial_multistart=true,refresh=false,seed=0))
const LARGE = focei(AcceptedWarmStarts(;multistart_every=10,initial_multistart=true,refresh=false,seed=7,
                                     n_draw=400,n_local=12,u_min=1e-6,d_min=0.5))
# Smallest |log(thr / x2(0))| over cells at the modes of fit, and the cell attaining it.
function switch_margin(x, fit)
    b = M.cell_b(DM, fit, x); s = exp(x[3])
    m = map(b) do bi
        k1,k2,tau = exp(x[1]+bi[1]),exp(x[2]+bi[2]),exp(x[4]+bi[3])
        abs(log((k1/(k1+k2)*tau/s)/(k2/(k1+k2))))
    end
    minimum(m), argmin(m)
end
profile = CSV.read(joinpath(STUDY,"results","profiles","profile_$(SCENARIO)_p4.csv"),DataFrame)
reference = only(profile.reference_objective |> unique)
rows = NamedTuple[]
started = time()
for r in eachrow(profile)
    x = [Float64(r[Symbol("xi_",j)]) for j in 1:7]
    theta = ComponentArray(M.clamp_inside(x),AXES)
    F_fresh,fit_fresh = M.focei_objective(DM,FRESH,EXTRA,theta)
    F_large,fit_large = M.focei_objective(DM,LARGE,EXTRA,theta)
    m_fresh,c_fresh = switch_margin(x,fit_fresh)
    m_large,c_large = switch_margin(x,fit_large)
    push!(rows,(point=Int(r.point),value=Float64(r.value),objective_stored=Float64(r.objective),objective_fresh_rerun=F_fresh,objective_large_multistart=F_large,
                switch_margin_fresh=m_fresh,switch_cell_fresh=c_fresh,switch_margin_large_multistart=m_large,switch_cell_large_multistart=c_large,
                reference_objective=reference,(Symbol("xi_",j)=>x[j] for j in 1:7)...))
    @printf("[%.0fs] point %d a=%.4f stored=%.6f fresh=%.6f large_multistart=%.6f margin=%.2g\n",time()-started,r.point,r.value,r.objective,F_fresh,F_large,m_fresh)
    flush(stdout)
    CSV.write(joinpath(OUT,"reevaluation_$(SCENARIO)_p4.csv.partial"),DataFrame(rows))
end
mv(joinpath(OUT,"reevaluation_$(SCENARIO)_p4.csv.partial"),joinpath(OUT,"reevaluation_$(SCENARIO)_p4.csv");force=true)
println("Finished $(nrow(profile)) points in $(round(time()-started;digits=1))s")
