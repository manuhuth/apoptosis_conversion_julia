"""Re-evaluation of the four SCTL log_tau profiles.

reevaluation_dir holds reevaluation_<scenario>_p4.csv written by reevaluate_tau.jl.
For every point of the log_tau profiles of SCTL_PA_SCSH, SCTL_SCSH, SCTL_PA and SCTL, the objective becomes the lowest of
the stored objective (fresh evaluation of profile.jl), the raw objective of the constrained fit (objective_raw of the
selected attempt) and the re-evaluation with a large inner multistart at the stored vector. The default inner
multistart misses inner modes at these points, so the check against one fresh evaluation is replaced by this
minimum for these points. The value is an upper bound of the profile, the other coordinates were not
re-optimized in the new modes.

The columns switch_margin and on_event_switch record whether a cell's inner mode sits on the event switch of model.jl
(thr = x2(0), |log(thr / x2(0))| <= 1e-8 at the fresh re-evaluation) and the stored objective is reproduced within 0.01
by both re-evaluations. On the switch the event likelihood is not differentiable, so the inner mode is not stationary
and the FOCEI gradient does not vanish at the profile point. The flag is a diagnostic and does not change the validity
of a point.
"""
from pathlib import Path
import numpy as np
import pandas as pd

SCENARIOS = ('SCTL_PA_SCSH', 'SCTL_SCSH', 'SCTL_PA', 'SCTL')
SWITCH_MARGIN, REPRODUCED = 1e-8, 0.01


def applies(scenario, parameter):
    return scenario in SCENARIOS and int(parameter) == 4


def lowest(d, scenario, reevaluation_dir, attempts):
    """Per point of d: objective_raw, objective_fresh_rerun, objective_large_multistart, objective_lowest, its source and the event-switch flag inputs."""
    r = pd.read_csv(Path(reevaluation_dir) / f'reevaluation_{scenario}_p4.csv', float_precision='round_trip')
    assert len(r) == len(d) and set(r.point) == set(d.point)
    r = r.set_index('point').loc[d.point]
    assert np.allclose(r.objective_stored, d.objective, rtol=0, atol=1e-12) and np.allclose(r.value, d.value, rtol=0, atol=1e-12)
    raw = []
    for point, objective in zip(d.point, d.objective):
        at = attempts[(attempts.point == point) & np.isfinite(attempts.objective)]
        raw.append(at.objective_raw.iloc[(at.objective - objective).abs().argmin()] if len(at) else np.nan)
    out = pd.DataFrame(dict(objective_stored=d.objective.to_numpy(), objective_raw=raw,
                            objective_fresh_rerun=r.objective_fresh_rerun.to_numpy(),
                            objective_large_multistart=r.objective_large_multistart.to_numpy(), switch_margin=r.switch_margin_fresh.to_numpy(),
                            switch_cell=r.switch_cell_fresh.to_numpy()), index=d.index)
    candidates = out[['objective_stored', 'objective_raw', 'objective_large_multistart']]
    out['objective_lowest'] = candidates.min(axis=1)
    out['objective_lowest_source'] = candidates.idxmin(axis=1).str.removeprefix('objective_')
    out['on_event_switch'] = (out.switch_margin.le(SWITCH_MARGIN) &
                              (out.objective_stored - out.objective_fresh_rerun).abs().le(REPRODUCED) &
                              (out.objective_stored - out.objective_large_multistart).abs().le(REPRODUCED))
    return out
