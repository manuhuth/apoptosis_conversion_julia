"""Collects the fits of the 50 starts of both arms.
Reads   out/<arm>/start_<k>/{summary.txt,parameter_estimate_*.txt,random_effect_modes_*.csv} (raw outputs of run_task.sh) for arm in weighted, unweighted.
Writes  results/<arm>/starts.csv (start, start_point_row, objective, status, iterations, time_seconds of the 50 starts),
        results/<arm>/parameter_estimate.txt and results/<arm>/random_effect_modes.csv (log_xi and random-effect modes of
        the start with the smallest objective), read by compare.jl.
Run     from any directory: python3 collect.py
"""
import glob, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
data = {}
for arm in ("weighted", "unweighted"):
    rows = []
    for d in glob.glob(str(HERE / "out" / arm / "start_*")):
        r = Path(d, "summary.txt").read_text().strip().split("\n")[1].split("\t")
        rows.append((int(r[0]), r))
    if not rows:
        sys.exit("no raw output found in out/, nothing written")
    data[arm] = sorted(rows)
for arm, rows in data.items():
    res = HERE / "results" / arm
    res.mkdir(parents=True, exist_ok=True)
    (res / "starts.csv").write_text("start,start_point_row,objective,status,iterations,time_seconds\n" +
                                    "".join(",".join(r) + "\n" for _, r in rows))
    best = min(rows, key=lambda x: float(x[1][2]))[1]
    d = HERE / "out" / arm / f"start_{best[0]}"
    for prefix, name in (("parameter_estimate_", "parameter_estimate.txt"), ("random_effect_modes_", "random_effect_modes.csv")):
        shutil.copy(next(d.glob(prefix + "*")), res / name)
    print(arm, len(rows), "starts, best start", best[0], "objective", best[2])
