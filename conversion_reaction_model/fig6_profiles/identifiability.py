"""Identifiability per scenario and side from the checks folder (results/profile_checks).
A side is 'yes' if a strictly valid point on it has R < exp(-0.5), 'no' if none does and all its
points are strictly valid, 'undetermined' if none does and some of its points are invalid.
Only k1, k2, s, tau are assessed.
Reads results/profile_checks/production_points_checks.csv, writes results/profile_checks/identifiability.csv.
Usage: python3 identifiability.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
ANA=Path(__file__).resolve().parent/'results'/'profile_checks'
THR=np.exp(-0.5)
d=pd.read_csv(ANA/'production_points_checks.csv',float_precision='round_trip')
d=d[d.parameter.isin([1,2,3,4])]
rows=[]
for (scenario,name),p in d.groupby(['scenario','parameter_name'],sort=False):
    row=dict(scenario=scenario,parameter=name.removeprefix('log_'))
    analytic=p.analytic.all()
    for side,s in (('left',p[p.value<p.baseline_value]),('right',p[p.value>p.baseline_value])):
        cross=s[s.strict_valid&s.R.lt(THR)]
        if analytic:status='not_in_objective'
        elif len(cross):status='yes'
        elif s.strict_valid.all():status='no'
        else:status='undetermined'
        # innermost valid crossing and invalid points between it and the optimum
        inner=cross.loc[(cross.value-cross.baseline_value).abs().idxmin()] if len(cross) else None
        between=s[(s.value-s.baseline_value).abs()<abs(inner.value-inner.baseline_value)] if inner is not None else s
        row.update({f'{side}':status,f'{side}_points':len(s),f'{side}_invalid':int((~s.strict_valid).sum()),
                    f'{side}_crossing_value':inner.value if inner is not None else np.nan,
                    f'{side}_invalid_inside_crossing':int((~between.strict_valid).sum()) if inner is not None else np.nan,
                    f'{side}_min_valid_R':s.R[s.strict_valid].min(),
                    # R regaining the threshold beyond the crossing means a second mode, not a closed interval
                    f'{side}_max_valid_R_beyond_crossing':s.R[s.strict_valid&~s.index.isin(between.index)&
                        ((s.value-s.baseline_value).abs()>abs(inner.value-inner.baseline_value))].max() if inner is not None else np.nan})
    row['regains_threshold']=bool((np.nanmax([row['left_max_valid_R_beyond_crossing'],row['right_max_valid_R_beyond_crossing'],-1.]))>=THR)
    row['identifiable']=('not_in_objective' if analytic else 'yes' if row['left']==row['right']=='yes'
                         else 'no' if 'no' in (row['left'],row['right']) else 'undetermined')
    rows.append(row)
out=pd.DataFrame(rows)
out.to_csv(ANA/'identifiability.csv',index=False)
print(out[['scenario','parameter','left','right','identifiable','left_invalid','right_invalid',
           'left_invalid_inside_crossing','right_invalid_inside_crossing','regains_threshold']].to_string(index=False))
