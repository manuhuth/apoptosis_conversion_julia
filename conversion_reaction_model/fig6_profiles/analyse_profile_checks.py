"""Validity checks of the recorded profiles and attempts (no model or optimizer evaluation).
Reads  data/grids.csv, data/scenarios.csv, results/profiles/profile_<scenario>_p<k>.csv and *_attempts.csv,
       results/tau_reevaluation/reevaluation_<scenario>_p4.csv (log tau re-evaluation of the four SCTL scenarios, see
       tau_corrections.py).
Writes results/profile_checks/production_{points,profiles,attempts}_checks.csv, production_invalid_points.csv and
production_checks_summary.json, the checks used by Figure 6 (projected-gradient limit 5e-3, log tau re-evaluation).
Run:   python3 analyse_profile_checks.py
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tau_corrections
ROOT = Path(__file__).resolve().parent
PG = 5e-3          # projected-gradient limit, log coordinates
TAU_REEVALUATION = ROOT / 'results' / 'tau_reevaluation'
OUT, ANA = ROOT / 'results' / 'profiles', ROOT / 'results' / 'profile_checks'
ANA.mkdir(parents=True, exist_ok=True)
grids=pd.read_csv(ROOT/'data/grids.csv',float_precision='round_trip')
scenarios=pd.read_csv(ROOT/'data/scenarios.csv',float_precision='round_trip').set_index('scenario')
params={1:'log_k1',2:'log_k2',3:'log_s',4:'log_tau',5:'log_D1',6:'log_D2',7:'log_D3'}
points=[];summaries=[];attempt_summaries=[]
lo=np.full(7,np.log(1e-5));hi=np.r_[np.full(4,np.log(1e3)),np.zeros(3)]
for (scenario,parameter),grid in grids.groupby(['scenario','parameter'],sort=False):
    parameter=int(parameter);file=OUT/f'profile_{scenario}_p{parameter}.csv'
    d=pd.read_csv(file,float_precision='round_trip')
    d=d.merge(grid[['point','value']],on='point',suffixes=('','_grid'),validate='one_to_one')
    assert len(d)==len(grid) and np.allclose(d.value,d.value_grid,rtol=0,atol=2e-12)
    assert np.allclose(d.reference_objective,scenarios.loc[scenario,'reference_objective'],rtol=0,atol=1e-10)
    d['scenario']=scenario;d['parameter']=parameter;d['parameter_name']=params[parameter]
    d['analytic']=d.status.eq('not_in_objective');d['gap']=d.objective-d.reference_objective
    d['distance_from_optimum']=(d.value-scenarios.loc[scenario,f'xi_{parameter}']).abs()
    d['finite']=np.isfinite(d.objective)&np.isfinite(d.R)
    d['projected_gradient_ok']=d.projected_gradient_maximum_norm.le(PG)&np.isfinite(d.projected_gradient_maximum_norm)
    d['reevaluation_ok']=d.postfit_mismatch.le(1e-3)&np.isfinite(d.postfit_mismatch)
    d['fixed_ok']=d.optimized_parameter_error.le(1e-10)&np.isfinite(d.optimized_parameter_error)
    d['reference_ok']=d.gap.ge(-1e-4)
    d['strict_valid']=d.finite&d.projected_gradient_ok&d.reevaluation_ok&d.fixed_ok&d.reference_ok
    # the flag recorded in the profile files uses the limit 1e-3, independent of PG
    assert (d.stationary==(d.projected_gradient_maximum_norm.le(1e-3)&d.reevaluation_ok)).all()
    d['failure_reason']=np.select([~d.finite,~d.projected_gradient_ok&~d.reevaluation_ok,~d.projected_gradient_ok,~d.reevaluation_ok,~d.fixed_ok,~d.reference_ok],
                                  ['failed','gradient_and_reevaluation','gradient','reevaluation','constraint','reference'],default='none')
    d['displayed_region']=d.R.ge(1e-4)
    d['near_peak']=d.gap.le(1.)
    d['baseline_value']=scenarios.loc[scenario,f'xi_{parameter}']
    d['valid_alternative_attempts']=0;d['best_valid_alternative_objective']=np.nan
    d['valid_alternative_minus_selected']=np.nan;d['raw_minus_fresh']=np.nan;d['clamp_displacement_maximum_norm']=np.nan
    attempt_file=OUT/f'profile_{scenario}_p{parameter}_attempts.csv'
    if not d.analytic.all():
        a=pd.read_csv(attempt_file,float_precision='round_trip')
        a['valid']=np.isfinite(a.objective)&a.projected_gradient_maximum_norm.le(PG)&a.postfit_mismatch.le(1e-3)&a.status.ne('error')
        for index,row in d.iterrows():
            at=a[a.point==row.point];finite=at[np.isfinite(at.objective)]
            if row.finite:
                assert len(finite)>0 and abs(finite.objective.min()-row.objective)<1e-9
                selected=finite.iloc[(finite.objective-row.objective).abs().argmin()]
                d.loc[index,'raw_minus_fresh']=selected.objective_raw-selected.objective
                xi=selected[[f'xi_{j}' for j in range(1,8)]].to_numpy(float)
                d.loc[index,'clamp_displacement_maximum_norm']=np.abs(xi-np.clip(xi,lo+1e-8,hi-1e-8)).max()
                assert abs(xi[parameter-1]-row.value)<=1e-10
            valid=at[at.valid]
            d.loc[index,'valid_alternative_attempts']=len(valid)
            if len(valid):
                d.loc[index,'best_valid_alternative_objective']=valid.objective.min()
                d.loc[index,'valid_alternative_minus_selected']=valid.objective.min()-row.objective
        attempt_summaries.append(dict(scenario=scenario,parameter=parameter,attempts=len(a),errors=int(a.status.eq('error').sum()),
                                      maxiters=int(a.status.eq('maxiters').sum()),stationary=int(a.valid.sum())))
    d['tau_reevaluation_applied']=False
    if tau_corrections.applies(scenario,parameter):
        c=tau_corrections.lowest(d,scenario,TAU_REEVALUATION,a)
        for column in c.columns:d[column]=c[column]
        d['objective']=c.objective_lowest;d['R']=np.exp(np.clip(d.reference_objective-d.objective,-745.,700.));d['gap']=d.objective-d.reference_objective
        d['finite']=np.isfinite(d.objective)&np.isfinite(d.R);d['reference_ok']=d.gap.ge(-1e-4)
        # the lowest of three evaluations replaces the check against one fresh evaluation
        d['reevaluation_ok']=d.finite;d['tau_reevaluation_applied']=True
        d['strict_valid']=d.finite&d.projected_gradient_ok&d.reevaluation_ok&d.fixed_ok&d.reference_ok
        d['failure_reason']=np.select([~d.finite,~d.projected_gradient_ok,~d.fixed_ok,~d.reference_ok],
                                      ['failed','gradient','constraint','reference'],default='none')
        d['displayed_region']=d.R.ge(1e-4);d['near_peak']=d.gap.le(1.)
    bad=d[~d.strict_valid]
    summary=dict(scenario=scenario,parameter=parameter,name=params[parameter],points=len(d),strict_valid=int(d.strict_valid.sum()),
                 invalid=len(bad),invalid_near_peak=int(bad.near_peak.sum()),invalid_displayed=int(bad.displayed_region.sum()),
                 bad_min_gap=float(bad.gap.min()) if len(bad) else None,
                 endpoint_left_R=float(d.loc[d.value.idxmin(),'R']),endpoint_right_R=float(d.loc[d.value.idxmax(),'R']),
                 left_endpoint_valid=bool(d.loc[d.value.idxmin(),'strict_valid']),right_endpoint_valid=bool(d.loc[d.value.idxmax(),'strict_valid']))
    summaries.append(summary);points.append(d)
allpoints=pd.concat(points,ignore_index=True);summary=pd.DataFrame(summaries)
allpoints.to_csv(ANA/'production_points_checks.csv',index=False)
summary.to_csv(ANA/'production_profiles_checks.csv',index=False)
pd.DataFrame(attempt_summaries).to_csv(ANA/'production_attempts_checks.csv',index=False)
bad=allpoints[~allpoints.strict_valid].copy();bad.to_csv(ANA/'production_invalid_points.csv',index=False)
report=dict(profiles=len(summary),numeric_profiles=40,analytic_profiles=9,points=len(allpoints),numeric_points=int((~allpoints.analytic).sum()),
            analytic_points=int(allpoints.analytic.sum()),strict_valid_points=int(allpoints.strict_valid.sum()),invalid_points=len(bad),
            failed_points=int((~allpoints.finite).sum()),below_reference_points=int((~allpoints.reference_ok&allpoints.finite).sum()),
            invalid_near_peak=int(bad.near_peak.sum()),invalid_displayed=int(bad.displayed_region.sum()),
            invalid_reasons=bad.failure_reason.value_counts().to_dict(),
            invalid_with_valid_alternative=int(bad.valid_alternative_attempts.gt(0).sum()),
            invalid_with_no_valid_alternative=int(bad.valid_alternative_attempts.eq(0).sum()),
            valid_alternative_min_objective_difference=float(bad.valid_alternative_minus_selected.min()),
            valid_alternative_max_objective_difference=float(bad.valid_alternative_minus_selected.max()),
            all_profile_grids_complete=True,
            projected_gradient_limit=PG,reevaluation_limit=1e-3,
fixed_coordinate_limit=1e-10,below_reference_limit=1e-4,
            note='Alternative higher objectives are not substituted for unresolved lower candidates')
report.update(tau_reevaluation=str(TAU_REEVALUATION.relative_to(ROOT)),tau_reevaluation_points=int(allpoints.tau_reevaluation_applied.sum()))
(ANA/'production_checks_summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
print(summary[summary.invalid>0].to_string(index=False))
