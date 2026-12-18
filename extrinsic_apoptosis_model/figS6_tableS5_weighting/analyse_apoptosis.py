"""Per-data-type fit quality table of the weighted (start 334 of the 600 start points) and the unweighted (start 41)
apoptosis fit: results/table_apoptosis.csv, read by plot_weighting.py (Figure S6, Table S5).
FOCEI is the first-order conditional estimation with interaction objective of the single-cell time-lapse data (SCTL).
Reads data/{split,pa,scsh,sctl}_{weighted_start334,unweighted_start41}.csv (model values at the stored estimates).
Run from this folder (or any other): python3 analyse_apoptosis.py   (runtime: seconds)
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "results"
OUT.mkdir(exist_ok=True)
relerr = lambda m, d: np.linalg.norm(m - d) / np.linalg.norm(d)
def metrics(model, data, sd):
    r = (data - model) / sd
    return dict(n=len(r), chi2=np.sum(r ** 2), chi2_per_point=np.mean(r ** 2), relative_error=relerr(model, data))

# ---------------------------------------------------------------- apoptosis
A = DATA
rows = []
spl = {f: pd.read_csv(A / f"split_{n}.csv").iloc[0] for f, n in (("weighted", "weighted_start334"), ("unweighted", "unweighted_start41"))}
for fit, n in (("weighted", "weighted_start334"), ("unweighted", "unweighted_start41")):
    pa = pd.read_csv(A / f"pa_{n}.csv").dropna(subset=["data"])
    tcp = pa[pa.dataset.str.startswith("tc") & (pa.time > 0)]     # t = 0 rows are the normalisation (1 or 0, exact)
    t0p = pa[pa.dataset.str.startswith("t0")]
    sc = pd.read_csv(A / f"scsh_{n}.csv")
    ce = pd.read_csv(A / f"sctl_{n}.csv")
    de, vo = ce[ce.kind == "death"], ce[ce.kind == "volume"]
    for d, x, sd, ll in (("PA time courses", tcp, tcp.sigma, None), ("PA t0 means", t0p, t0p.sigma, None),
                         ("SCSH", sc, sc.standard_error, spl[fit].scsh), ("SCTL death times", de, 5.0, None),
                         ("SCTL volumes", vo, 300.0, None)):
        rows.append(dict(model="apoptosis", data=d, fit=fit, **metrics(x.model.values, x.data.values, np.asarray(sd)),
                         log_likelihood=ll))
    rows.append(dict(model="apoptosis", data="PA (all)", fit=fit, log_likelihood=spl[fit].pa))
    rows.append(dict(model="apoptosis", data="SCTL (all, unweighted FOCEI)", fit=fit, log_likelihood=spl[fit].sctl_unweighted))
    rows.append(dict(model="apoptosis", data="SCTL (all, weighted FOCEI)", fit=fit, log_likelihood=spl[fit].sctl_weighted))
ta = pd.DataFrame(rows)
ta.to_csv(OUT / "table_apoptosis.csv", index=False)
print("\nApoptosis per data type (weighted: start 334, unweighted: start 41)")
print(ta.round(4).to_string(index=False))
# per measurand of the PA time courses: chi2 of the unweighted and the weighted fit
for fit, n in (("weighted", "weighted_start334"), ("unweighted", "unweighted_start41")):
    pa = pd.read_csv(A / f"pa_{n}.csv").dropna(subset=["data"])
    pa = pa[pa.dataset.str.startswith("tc") & (pa.time > 0)]
    print(f"{fit} PA time-course chi2 per measurand:", (((pa.data - pa.model) / pa.sigma) ** 2).groupby(pa.measurand).sum().round(2).to_dict())

