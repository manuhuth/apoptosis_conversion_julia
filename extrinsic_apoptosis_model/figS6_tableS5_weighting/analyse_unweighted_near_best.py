"""Fit quality of the 27 near-best unweighted optima of the apoptosis multistart (Supplementary Results, Effect of weighting).
The 27 optima are the finished starts of the unweighted multistart (starts 1 to 100 of the 600 start points) whose unweighted
objective lies within 100 of the best value (start 41, objective -2626.7136). Start 89 lies in this window but did not finish
within 1000 iterations and is excluded. The reported range of the mean squared normalized residual of the population-average (PA)
p43 data (4.08 to 4.72) is the column time_course_p43 of the output.

Reads   data/unweighted_near_best/{split,pa,scsh,sctl}_unweighted_<start>.csv   (model values at the stored estimate of each start)
Writes  results/unweighted_near_best_residuals.csv   one row per start: objective parts, mean squared normalized residuals (chi2/n) of
        PA time courses (pa_time_courses, and per measurand time_course_*), single-cell snapshot data (scsh) and the
        single-cell time-lapse (SCTL) death times and volumes
        results/unweighted_near_best_starts.tsv is the list of the 27 starts (start, iterations, objective_unweighted), shipped as a result.
Run     python3 analyse_unweighted_near_best.py     (from any folder, seconds)
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
D, OUT = ROOT / "data" / "unweighted_near_best", ROOT / "results"
c2 = lambda m, d, s: np.mean(((np.asarray(d) - np.asarray(m)) / np.asarray(s)) ** 2)
rows = []
for sp_file in sorted(D.glob("split_unweighted_*.csv")):
    K = int(sp_file.stem.split("_")[-1]); n = f"unweighted_{K}"
    sp = pd.read_csv(sp_file).iloc[0]
    pa = pd.read_csv(D / f"pa_{n}.csv").dropna(subset=["data"])
    tc = pa[pa.dataset.str.startswith("tc") & (pa.time > 0)]
    sc = pd.read_csv(D / f"scsh_{n}.csv"); ce = pd.read_csv(D / f"sctl_{n}.csv")
    de, vo = ce[ce.kind == "death"], ce[ce.kind == "volume"]
    r = dict(start=K, objective_unweighted=sp.objective_unweighted, objective_weighted=sp.objective_weighted,
             sctl_weighted=sp.sctl_weighted, sctl_unweighted=sp.sctl_unweighted, pa_log_likelihood=sp.pa,
             scsh_log_likelihood=sp.scsh, pa_time_courses=c2(tc.model, tc.data, tc.sigma), scsh=c2(sc.model, sc.data, sc.standard_error),
             death=c2(de.model, de.data, 5.0), volume=c2(vo.model, vo.data, 300.0))
    for m, x in tc.groupby("measurand"): r["time_course_" + m] = c2(x.model, x.data, x.sigma)
    rows.append(r)
t = pd.DataFrame(rows).sort_values("objective_unweighted")
t.to_csv(OUT / "unweighted_near_best_residuals.csv", index=False)
print(f"{len(t)} starts, PA p43 mean squared normalized residual {t.time_course_p43.min():.2f} to {t.time_course_p43.max():.2f}")
