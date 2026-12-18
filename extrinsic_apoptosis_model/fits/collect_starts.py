"""Per-start tables of the multistart fits (rows all, cd95, sctl_pa, sctl_scsh, pa_scsh).

    python3 collect_starts.py [FITDIR]      FITDIR = output folder of run_local.sh (default ./out)

Reads FITDIR/<row>/trace_<k>.csv and parameter_estimate_<k>.txt and, for pa_scsh, the optimizer status from
FITDIR/pa_scsh/stdout_<k>.txt. Writes FITDIR/<row>_starts.csv with one line per start: done (the parameter estimate file
exists), status (pa_scsh), iterations and objective (last trace line), objective_minimum_over_trace, time_seconds (wall time of
the run), used (done and objective < 1e9). The best start is the used start with the smallest objective. The saved tables of
the paper are in results/<row>/starts.csv (all 600 starts of every row).
"""
import csv, re, sys
from pathlib import Path

FIT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
ROWS = ["all", "cd95", "sctl_pa", "sctl_scsh", "pa_scsh"]
N, OBJECTIVE_MAX = 600, 1e9
if not any((FIT / row).is_dir() and any((FIT / row).glob("trace_*.csv")) for row in ROWS):
    sys.exit("no raw output found, nothing written")

for row in ROWS:
    d = FIT / row
    if not d.is_dir():
        continue
    rows = []
    for k in range(1, N + 1):
        trace = d / f"trace_{k}.csv"
        lines = [l for l in trace.read_text().splitlines() if l] if trace.exists() else []
        if not lines:
            rows.append(dict(start=k, done=False, used=False))
            continue
        last = [float(v) for v in lines[-1].split(",")]
        done = (d / f"parameter_estimate_{k}.txt").exists()
        status = ""
        log = d / f"stdout_{k}.txt"
        if row == "pa_scsh" and log.exists():
            m = re.search(r"status (\S+)", log.read_text())
            status = m.group(1) if m else ""
        rows.append(dict(start=k, done=done, status=status, iterations=int(last[0]), objective=last[2],
                         objective_minimum_over_trace=min(float(l.split(",")[2]) for l in lines),
                         time_seconds=round(last[1]), used=done and last[2] < OBJECTIVE_MAX))
    keys = ["start", "done", "status", "iterations", "objective", "objective_minimum_over_trace", "time_seconds", "used"]
    with open(FIT / f"{row}_starts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, restval="", lineterminator="\n"); w.writeheader(); w.writerows(rows)
    used = [r for r in rows if r["used"]]
    if used:
        best = min(used, key=lambda r: r["objective"])
        print(f"{row}: {len(used)} of {N} starts used, best start {best['start']}, objective {best['objective']!r}")
