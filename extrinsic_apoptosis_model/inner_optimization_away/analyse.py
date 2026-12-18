"""Per-cell summaries of the inner-optimization study away from the optimum.

python3 analyse.py [<raw dir with one folder per parameter vector> [<result dir>]]
Defaults: results/raw (written by study.jl, not shipped) and results. Writes per_cell.csv to the result dir and prints a summary.

For each parameter vector and cell, with best = largest log joint density over all solves of the cell:
  near_best      random starts within TOL of best (of 500)
  n_modes        distinct optima among the finite random solves, sorted values split at gaps > TOL
  prior_mean_gap best minus the solve from the prior mean (the start of a run without inner multistart)
  accepted_warm_starts_gap  best minus the best of the prior-mean solve and the production multistart solves
"""
import csv
import json
import math
import sys
from pathlib import Path

TOL = 1e-4
here = Path(__file__).resolve().parent
out, dest = map(Path, sys.argv[1:3]) if len(sys.argv) > 1 else (here / "results" / "raw", here / "results")
if not out.is_dir() or not any(out.glob("*/cell_*.csv")):
    sys.exit("no raw output found, nothing written")
dest.mkdir(parents=True, exist_ok=True)
cells, summary = [], {}
for folder in sorted(p for p in out.iterdir() if p.is_dir()):
    rows_theta = []
    for source in sorted(folder.glob("cell_*.csv")):
        with source.open() as handle:
            rows = list(csv.DictReader(handle))
        logf = [float(r["log_joint_density"]) for r in rows]
        finite = [v for v in logf if math.isfinite(v)]
        best = max(finite)
        rand = sorted((v for r, v in zip(rows, logf) if r["kind"] == "random" and math.isfinite(v)), reverse=True)
        pm = max(v for r, v in zip(rows, logf) if r["kind"] == "prior_mean")
        aws = max(v for r, v in zip(rows, logf) if r["kind"] in ("prior_mean", "accepted_warm_starts"))
        row = dict(theta=folder.name, cell=int(rows[0]["cell"]), experiment=rows[0]["experiment"],
                   n_random=sum(r["kind"] == "random" for r in rows), n_accepted_warm_starts=sum(r["kind"] == "accepted_warm_starts" for r in rows),
                   n_nonfinite=len(logf) - len(finite), n_errors=sum(bool(r["error"]) for r in rows),
                   best_log_joint_density=best, near_best=sum(best - v <= TOL for v in rand),
                   n_modes=1 + sum(a - b > TOL for a, b in zip(rand, rand[1:])) if rand else 0,
                   prior_mean_gap=best - pm, accepted_warm_starts_gap=best - aws,
                   seconds=sum(float(r["seconds"]) for r in rows))
        rows_theta.append(row)
    cells += rows_theta
    if rows_theta:
        summary[folder.name] = dict(
            cells=len(rows_theta),
            random_solves=sum(r["n_random"] for r in rows_theta),
            near_best=sum(r["near_best"] for r in rows_theta),
            cells_all_near_best=sum(r["near_best"] == r["n_random"] for r in rows_theta),
            cells_multiple_modes=sum(r["n_modes"] > 1 for r in rows_theta),
            prior_mean_hits=sum(r["prior_mean_gap"] <= TOL for r in rows_theta),
            accepted_warm_starts_hits=sum(r["accepted_warm_starts_gap"] <= TOL for r in rows_theta),
            max_prior_mean_gap=max(r["prior_mean_gap"] for r in rows_theta),
            sum_prior_mean_gap=sum(r["prior_mean_gap"] for r in rows_theta),
            max_accepted_warm_starts_gap=max(r["accepted_warm_starts_gap"] for r in rows_theta),
            nonfinite=sum(r["n_nonfinite"] for r in rows_theta),
            errors=sum(r["n_errors"] for r in rows_theta),
            core_seconds=sum(r["seconds"] for r in rows_theta))
with (dest / "per_cell.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(cells[0]))
    writer.writeheader()
    writer.writerows(cells)
print(json.dumps(summary, indent=1))
