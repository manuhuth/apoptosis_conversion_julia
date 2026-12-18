"""Profile design of Figure 6: grids, scenario table, task list and the nine analytic flat profiles.
Reads  ../fits/results/summary.csv (best objective and start of the 200-start fit per scenario) and
       ../fits/results/<scenario>/parameter_estimate.txt (best fit per scenario, log scale).
Writes data/grids.csv, data/scenarios.csv, data/tasks.csv and results/profiles/profile_<scenario>_p<k>.csv for the nine
profiles of parameters that do not enter the objective (R = 1 exactly). No model evaluation.
Run:  python3 make_grids.py      (the shipped files are the output of this script)
"""
from pathlib import Path
import numpy as np
import pandas as pd

# remove only numerically equivalent abscissae; prefer exact reference anchors
GRID_ATOL=1e-10

def tolerance_unique(values, anchors=(), atol=GRID_ATOL):
    ordered=sorted(set(float(v) for v in values))
    clusters=[]
    for value in ordered:
        if clusters and value-clusters[-1][-1]<=atol:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    result=[]
    for cluster in clusters:
        chosen=cluster[0]
        for anchor in anchors:
            if float(anchor) in cluster:
                chosen=float(anchor)
                break
        result.append(chosen)
    return result

HERE = Path(__file__).resolve().parent
SCENARIOS = ['SCTL_PA_SCSH', 'PA_SCSH', 'SCTL_SCSH', 'SCTL_PA', 'SCTL', 'PA', 'SCSH']
INPUT = HERE / 'data'
PROFILES = HERE / 'results' / 'profiles'
FITS = HERE.parent / 'fits' / 'results'
PROFILES.mkdir(parents=True, exist_ok=True)
summary = pd.read_csv(FITS / 'summary.csv').set_index('scenario')
true = np.log([.6, .05, 2.5, .9, .1, .1, .1])
lower, upper = np.full(7, np.log(1e-5)), np.r_[np.full(4, np.log(1e3)), np.zeros(3)]
rows, grids, tasks = [], [], []
for index, scenario in enumerate(SCENARIOS, 1):
    optimum = np.loadtxt(FITS / scenario / 'parameter_estimate.txt')
    rows.append(dict(scenario=scenario, scenario_index=index,
                     reference_objective=float(summary.loc[scenario, 'best_objective']),
                     source_start=int(summary.loc[scenario, 'best_start']),
                     **{f'xi_{j+1}': v for j, v in enumerate(optimum)}))
    for j in range(7):
        lo, hi = lower[j] + 1e-8, upper[j] - 1e-8
        centers = [optimum[j]]
        # The SCSH-only objective has an exact rate/variance exchange symmetry.
        # Resolve both branches near their own optima, not only the selected label.
        if scenario == 'SCSH' and j in (0, 1, 4, 5):
            centers.append(optimum[{0: 1, 1: 0, 4: 5, 5: 4}[j]])
        values = np.r_[np.linspace(lo, hi, 33), optimum[j], true[j],
                       *[np.linspace(max(lo, v-2), min(hi, v+2), 81) for v in centers]]
        values = np.asarray(tolerance_unique(values[(values >= lo) & (values <= hi)],
                                            [optimum[j],true[j],lo,hi]+centers[1:]))
        for k, value in enumerate(values):
            grids.append(dict(scenario=scenario, parameter=j+1, point=k+1, value=float(value)))
        if 'SCTL' in scenario.split('_') or j in (0, 1, 4, 5):
            tasks.append(dict(task=len(tasks), scenario=scenario, parameter=j+1,
                              points=len(values)))
        else:
            # This is an exact structural property, not a numerical profile result.
            table = pd.DataFrame(dict(point=np.arange(1,len(values)+1), value=values,
                                      objective=np.full(len(values),summary.loc[scenario,'best_objective']),
                                      reference_objective=np.full(len(values),summary.loc[scenario,'best_objective']),
                                      R=np.ones(len(values)), status='not_in_objective',
                                      attempts=0, selected_seed='analytic', seconds=0.,
                                      optimized_parameter_error=0.,stationary=True,projected_gradient_maximum_norm=0.,
                                      gradient_maximum_norm=0.,postfit_mismatch=0.,function_evaluations=0,iterations=0))
            table.to_csv(PROFILES / f'profile_{scenario}_p{j+1}.csv',index=False)
pd.DataFrame(rows).to_csv(INPUT / 'scenarios.csv',index=False)
pd.DataFrame(grids).to_csv(INPUT / 'grids.csv',index=False)
pd.DataFrame(tasks).to_csv(INPUT / 'tasks.csv',index=False)
print(f'{len(tasks)} numerical profiles, 9 structurally absent profiles; grid points per fitted profile '+str(sorted(set(t['points'] for t in tasks))))
