"""Coverage of the sandwich Wald intervals (parameter_estimate +- 1.96 standard_error, nominal 95 %) over the 100 datasets.

Run from this folder (or any other): python3 coverage.py   (runtime: seconds)
Reads   results/intervals.csv (collect_results.py), data/true_parameters.txt
Writes  results/coverage_long.csv, results/coverage_by_parameter.csv
"""
from pathlib import Path
import numpy as np, pandas as pd
here = Path(__file__).resolve().parent
res = here / "results"
ivs = pd.read_csv(res / "intervals.csv")
rows = []
for ds in sorted(ivs.dataset.unique()):
    iv = ivs[ivs.dataset == ds].drop(columns="dataset").reset_index(drop=True)
    iv["dataset"] = ds
    rows.append(iv)
long = pd.concat(rows)
long["finite"] = np.isfinite(long.standard_error)
long["covered"] = long.finite & (long.lower <= long.truth) & (long.truth <= long.upper)
long["width"] = long.upper - long.lower
long.to_csv(res / "coverage_long.csv", index=False)
g = long.groupby("parameter", sort=False)
summ = pd.DataFrame({
    "n_datasets": g.size(),
    "n_finite_standard_error": g.finite.sum(),
    "n_nonfinite_standard_error": g.size() - g.finite.sum(),
    "n_covered": g.covered.sum(),
    "coverage_finite": g.apply(lambda x: x.covered[x.finite].mean(), include_groups=False),
    "coverage_all": g.covered.mean(),  # non-finite standard errors count as not covered
    "mean_width": g.apply(lambda x: x.width[x.finite].mean(), include_groups=False),
    "median_width": g.apply(lambda x: x.width[x.finite].median(), include_groups=False),
    "mean_error": g.apply(lambda x: (x.parameter_estimate - x.truth).mean(), include_groups=False),
    "root_mean_squared_error": g.apply(lambda x: np.sqrt(((x.parameter_estimate - x.truth) ** 2).mean()), include_groups=False),
})
# Monte Carlo standard error of the coverage at the nominal level
summ["monte_carlo_standard_error_95"] = np.sqrt(0.95 * 0.05 / summ.n_finite_standard_error)
summ["note"] = ["unreliable (Hessian diagonal below finite-difference resolution)" if p == "log_koF" else "" for p in summ.index]
summ.to_csv(res / "coverage_by_parameter.csv")
print(summ.round(3).to_string())
