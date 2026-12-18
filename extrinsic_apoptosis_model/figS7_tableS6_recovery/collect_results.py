"""Collect the per-dataset results of the simulation study (written by study.jl / run_local.sh) into two compact files.

Usage: python3 collect_results.py [raw dir, default results/raw]
Reads   <raw>/d<ddd>/start<k>/{errors.csv, parameter_estimate.txt}   k = 1..10 (estimates of starts 2..10 only are needed)
        <raw>/d<ddd>/sandwich/intervals.csv
Writes  results/starts_final.csv   dataset, start, objective, iterations, stop, xi_1..xi_35 (final estimate of each fit)
        results/intervals.csv     all sandwich Wald intervals, one row per dataset and parameter
(The shipped files were collected from the 100 datasets.)
"""
import glob, os, sys
from pathlib import Path
import pandas as pd

here = Path(__file__).resolve().parent
raw = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "results" / "raw"
starts, intervals = [], []
for d in sorted(glob.glob(str(raw / "d[0-9][0-9][0-9]"))):
    ds = int(os.path.basename(d)[1:])
    need = [f"{d}/start{k}/errors.csv" for k in range(1, 11)] + [f"{d}/start{k}/parameter_estimate.txt" for k in range(2, 11)]
    need.append(f"{d}/sandwich/intervals.csv")
    missing = [os.path.relpath(f, raw) for f in need if not os.path.isfile(f)]
    if missing:
        sys.exit(f"incomplete raw output of dataset {ds} (missing {', '.join(missing)}), nothing written")
    for k in range(1, 11):
        e = pd.read_csv(f"{d}/start{k}/errors.csv").iloc[0]
        xi = open(f"{d}/start{k}/parameter_estimate.txt").read().split() if k >= 2 else [""] * 35
        starts.append([ds, k, e.objective, int(e.iterations), e.stop] + xi)
    iv = pd.read_csv(f"{d}/sandwich/intervals.csv")
    iv.insert(0, "dataset", ds)
    intervals.append(iv)
if not intervals:
    sys.exit("no raw output found, nothing written")
cols = ["dataset", "start", "objective", "iterations", "stop"] + [f"xi_{j}" for j in range(1, 36)]
pd.DataFrame(starts, columns=cols).to_csv(here / "results" / "starts_final.csv", index=False)
pd.concat(intervals).to_csv(here / "results" / "intervals.csv", index=False)
print(f"{len(intervals)} datasets collected")
