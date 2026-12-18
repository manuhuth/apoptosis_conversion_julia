"""Collects the fits of the 7 scenarios of Figure 4.
Reads   out/<SCEN>/parameter_estimate_*.txt and trace_*.csv (raw outputs of run_task.sh), if the folder out/<SCEN> exists, and
        results/<SCEN>/starts.csv otherwise.
Writes  results/<SCEN>/starts.csv (objective, iterations, time in seconds and log_xi of all starts; only if out/<SCEN>
        exists), results/<SCEN>/parameter_estimate.txt (log_xi of the start with the smallest objective, 17 digits) and
        results/summary.csv.
Run     from this folder: python3 collect.py  (needs numpy and pandas)
"""
import glob, re, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
SCEN = ["SCTL_PA_SCSH", "PA_SCSH", "SCTL_SCSH", "SCTL_PA", "SCTL", "PA", "SCSH"]
rows = []
for sc in SCEN:
    res = HERE / "results" / sc
    res.mkdir(parents=True, exist_ok=True)
    raw = HERE / "out" / sc
    if raw.is_dir():
        starts = []
        files = glob.glob(str(raw / "parameter_estimate_*.txt"))
        if not files:
            sys.exit(f"no raw output found in out/{sc}, nothing written")
        for f in files:
            k = int(re.search(r"_(\d+)\.txt$", f).group(1))
            last = np.loadtxt(f.replace("parameter_estimate_", "trace_").replace(".txt", ".csv"), delimiter=",", ndmin=2)[-1]
            starts.append(dict(start=k, objective=last[2], iterations=int(last[0]), time_seconds=last[1],
                               **{f"xi_{j + 1}": x for j, x in enumerate(np.loadtxt(f))}))
        pd.DataFrame(starts).sort_values("start").to_csv(res / "starts.csv", index=False)
    d = pd.read_csv(res / "starts.csv", float_precision="round_trip")
    d = d[np.isfinite(d.objective)].sort_values("objective")
    best = d.iloc[0]
    np.savetxt(res / "parameter_estimate.txt", best[[f"xi_{j}" for j in range(1, 8)]].values.astype(float), fmt="%.17g")
    rows.append(dict(scenario=sc, finished=len(d), best_objective=best.objective, best_start=int(best.start),
                     within_1e3=int((d.objective - best.objective <= 1e-3).sum()), within_0p1=int((d.objective - best.objective <= 0.1).sum()),
                     var_10_best=np.var(d.objective.values[:10], ddof=1), stopped_at_1000=int((d.iterations >= 1000).sum()),
                     median_time_seconds=float(np.median(d.time_seconds))))
summary = pd.DataFrame(rows)
summary.to_csv(HERE / "results" / "summary.csv", index=False)
print(summary.to_string())
