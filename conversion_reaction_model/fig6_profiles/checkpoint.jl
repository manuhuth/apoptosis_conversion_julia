# CSV checkpoint helpers only; no model or likelihood evaluations.
profile_checkpoint_index(rows)=Dict{Int,NamedTuple}(Int(row.point)=>row for row in rows)

function recorded_profile_point(row)
    string(row.status) in ("failed","error","missing","") && return false
    isfinite(row.objective) || return false
    all(j->hasproperty(row,Symbol("xi_",j)) && isfinite(getproperty(row,Symbol("xi_",j))),1:7)
end

# The numerical quality gate also governs whether a checkpoint is skipped.
# A finite but unresolved lower candidate remains recorded and must be retried.
function quality_valid_profile_point(row)
    recorded_profile_point(row) || return false
    coalesce(row.stationary,false) || return false
    isfinite(row.projected_gradient_maximum_norm) && row.projected_gradient_maximum_norm<=1e-3 || return false
    isfinite(row.postfit_mismatch) && row.postfit_mismatch<=1e-3 || return false
    isfinite(row.optimized_parameter_error) && row.optimized_parameter_error<=1e-10 || return false
    row.objective>=row.reference_objective-1e-4
end

function quality_valid_candidate(candidate,reference)
    candidate!==nothing && isfinite(candidate.objective) && candidate.stationary &&
    candidate.projected_gradient_maximum_norm<=1e-3 && candidate.postfit_mismatch<=1e-3 &&
    candidate.error_fixed<=1e-10 && candidate.objective>=reference-1e-4
end

# A lower unresolved objective is never replaced by a higher passing alternative.
# Exact objective ties prefer a candidate satisfying the quality gate.
function prefer_candidate(candidate,best,reference)
    best===nothing || candidate.objective<best.objective ||
        (candidate.objective==best.objective && quality_valid_candidate(candidate,reference) && !quality_valid_candidate(best,reference))
end

# Attempts of the first pass lack the retry diagnostics (restart round, clamp and mode displacements, initial vector).
# Normalize all rows before writing one append-only table.
function normalize_attempt(row)
    merge((;restart_round=0,objective_clamp_displacement_maximum_norm=NaN,
           inner_mode_displacement_maximum_norm=NaN,inner_modes_changed=-1,
           (Symbol("initial_xi_",j)=>NaN for j in 1:7)...),row)
end

function candidate_from_attempt(row,point,a,parameter)
    Int(row.point)==point && isfinite(row.objective) && row.objective<1e9 || return nothing
    string(row.status) in ("error","failed") && return nothing
    xi=[Float64(getproperty(row,Symbol("xi_",j))) for j in 1:7]
    all(isfinite,xi) || return nothing
    error_fixed=abs(xi[parameter]-a)
    error_fixed<=1e-10 || error("Recorded attempt fixed-coordinate mismatch at point$point")
    (;xi,objective=Float64(row.objective),objective_raw=Float64(row.objective_raw),gradient_maximum_norm=Float64(row.gradient_maximum_norm),
      projected_gradient_maximum_norm=Float64(row.projected_gradient_maximum_norm),stationary=coalesce(row.stationary,false),
      postfit_mismatch=Float64(row.postfit_mismatch),function_evaluations=Int(row.function_evaluations),status=String(row.status),
      iterations=Int(row.iterations),error_fixed)
end

function lowest_recorded_candidate(attempts,point,a,parameter,reference)
    best=nothing;label="none"
    for row in attempts
        candidate=candidate_from_attempt(row,point,a,parameter)
        candidate===nothing && continue
        if prefer_candidate(candidate,best,reference)
            best=candidate;label="recorded:"*String(row.seed)
        end
    end
    best,label
end

# An interrupted run may leave a newer attempt checkpoint than the selected-point CSV.
# Restore its lower candidate before deciding that a valid row can be skipped.
function restore_best_candidates!(rows,attempts,parameter,reference)
    changed=false
    for index in eachindex(rows)
        row=rows[index]
        best,label=lowest_recorded_candidate(attempts,Int(row.point),Float64(row.value),parameter,reference)
        best===nothing && continue
        replace=!recorded_profile_point(row) || best.objective<row.objective ||
            (best.objective==row.objective && quality_valid_candidate(best,reference) && !quality_valid_profile_point(row))
        replace || continue
        rows[index]=merge(row,(;objective=best.objective,R=exp(clamp(reference-best.objective,-745.,700.)),status=best.status,
            attempts=count(a->Int(a.point)==Int(row.point),attempts),selected_seed=label,
            optimized_parameter_error=best.error_fixed,stationary=best.stationary,
            projected_gradient_maximum_norm=best.projected_gradient_maximum_norm,gradient_maximum_norm=best.gradient_maximum_norm,
            postfit_mismatch=best.postfit_mismatch,function_evaluations=best.function_evaluations,iterations=best.iterations,
            (Symbol("xi_",j)=>best.xi[j] for j in 1:7)...))
        changed=true
    end
    changed
end

function retry_seeds(rows,attempts,point,a,parameter,previous,optimum,scenario,reference)
    seeds=Tuple{String,Vector{Float64}}[]
    recorded,_=lowest_recorded_candidate(attempts,point,a,parameter,reference)
    recorded!==nothing && push!(seeds,("saved_lower_candidate",copy(recorded.xi)))
    push!(seeds,("continuation",copy(previous)),("optimum",copy(optimum)))
    # Neighbors are quality-valid under the same gate, independently of traversal order.
    valid=filter(quality_valid_profile_point,rows)
    for (label,neighbors) in (("nearest_valid_left",filter(r->r.value<a,valid)),
                              ("nearest_valid_right",filter(r->r.value>a,valid)))
        isempty(neighbors) && continue
        near=neighbors[argmin(abs.([r.value-a for r in neighbors]))]
        push!(seeds,(label*":point"*string(near.point),[Float64(getproperty(near,Symbol("xi_",j))) for j in 1:7]))
    end
    best_valid=nothing;valid_label=""
    for row in attempts
        candidate=candidate_from_attempt(row,point,a,parameter)
        quality_valid_candidate(candidate,reference) || continue
        if best_valid===nothing || candidate.objective<best_valid.objective
            best_valid=candidate;valid_label="passing_attempt:"*String(row.seed)
        end
    end
    best_valid!==nothing && push!(seeds,(valid_label,copy(best_valid.xi)))
    if scenario=="SCSH"
        swapped=copy(optimum);swapped[[1,2,5,6]]=optimum[[2,1,6,5]]
        push!(seeds,("exchange",swapped))
    end
    seeds
end

function load_profile_checkpoint(output_file,attempt_file,grid,reference)
    rows=NamedTuple[];attempts=NamedTuple[]
    if isfile(output_file)
        table=CSV.read(output_file,DataFrame)
        length(unique(table.point))==nrow(table) || error("Duplicate point IDs in profile checkpoint")
        expected=Dict(Int(r.point)=>Float64(r.value) for r in eachrow(grid))
        for row in eachrow(table)
            point=Int(row.point)
            haskey(expected,point) || error("Checkpoint point$point is absent from this grid")
            abs(row.value-expected[point])<=1e-12 || error("Checkpoint/grid value mismatch at point$point")
            abs(row.reference_objective-reference)<=1e-8 || error("Checkpoint/reference mismatch at point$point")
            push!(rows,NamedTuple(row))
        end
        if !isempty(rows) && (!isfile(attempt_file) || filesize(attempt_file)==0)
            error("Profile checkpoint exists without its attempt history")
        end
    end
    if isfile(attempt_file) && filesize(attempt_file)>0
        table=CSV.read(attempt_file,DataFrame)
        append!(attempts,[normalize_attempt(NamedTuple(row)) for row in eachrow(table)])
    end
    rows,attempts
end
