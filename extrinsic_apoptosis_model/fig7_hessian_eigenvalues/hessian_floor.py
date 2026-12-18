# Eigenvalues of the SCTL+SCSH Hessians (results/hessian_sctl_scsh_rank<r>_start<k>, step h = 3e-4, cell 160 kept on its mode) with the
# resolution floor 3.4 (largest |negative eigenvalue| over the 10 starts, 3.363, rounded up): |lambda| <= floor counts as
# not resolved. The Hessian files are named rank<r>_start<k>; the objective of each start comes from results/refit_sctl_scsh_rank<r>_start<k>.
# Reads  results/hessian_sctl_scsh_*/eigenvalues.csv, results/refit_sctl_scsh_*/summary.csv
# Writes results/hessian_spectrum_sctl_scsh_floor.csv (input of spectrum_five_rows.py)
#   python3 hessian_floor.py   (from this folder or any other)
import csv, glob, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
FLOOR = 3.4
rows = []
for d in sorted(glob.glob(f'{HERE}/results/hessian_sctl_scsh_*/')):
    name = d.rstrip('/').split('/')[-1].removeprefix('hessian_sctl_scsh_'); start = int(name.split('start')[1])
    objective = float(next(csv.DictReader(open(f'{HERE}/results/refit_sctl_scsh_{name}/summary.csv')))['objective_estimate'])
    ev = np.sort(np.loadtxt(d + 'eigenvalues.csv'))
    n = int((abs(ev) > FLOOR).sum())
    rows += [(start, objective, i + 1, e, abs(e) > FLOOR, n) for i, e in enumerate(ev)]
with open(f'{HERE}/results/hessian_spectrum_sctl_scsh_floor.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['start', 'objective', 'index', 'eigenvalue', 'resolved', 'n_resolved'])
    w.writerows(rows)
for s in dict.fromkeys(r[0] for r in rows):
    r = [x for x in rows if x[0] == s]; print(s, r[0][1], r[0][5], 'of', len(r), 'smallest resolved', min(x[3] for x in r if x[4]))
