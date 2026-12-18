# Five-row Figure 7 spectrum table (long format, one line per eigenvalue) with the common resolution floor 3.4
# (columns resolved / n_resolved; the figure itself counts eigenvalues < 1e-5, see plot_spectrum.py).
# Rows: all (10 starts), cd95, sctl_pa, pa_scsh, sctl_scsh (10 starts each, rank = order by final objective).
# Reads  results/hessian_<row>_rank<r>_start<k>/ eigenvalues.csv, objective_check.csv and, where present, hessian_focei.csv
#        (unsymmetrised first-order conditional estimation with interaction (FOCEI) Hessian block over the free parameters, for asymmetry_max);
#        ../tableS7_parameter_estimates/results/hessian.csv (all-data Hessian of the best start, eigenvalues recomputed);
#        results/hessian_spectrum_sctl_scsh_floor.csv (written by hessian_floor.py)
# Writes results/hessian_spectrum_five_rows_floor.csv (input of plot_spectrum.py)
#   python3 hessian_floor.py; python3 spectrum_five_rows.py   (from this folder or any other)
import csv, glob, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = f'{HERE}/results'
S7 = f'{HERE}/../tableS7_parameter_estimates/results'    # Hessian and objective of the all-data start 334 are stored there only
FLOOR = 3.4
base = os.path.basename
rank_of = lambda p: int(base(p).split('rank')[1].split('_')[0])
start_of = lambda p: int(base(p).split('start')[1])
pts = []    # (row, rank, start, objective, eigenvalues, asym max |H_FOCEI - H_FOCEI'| or nan)

H = np.loadtxt(f'{S7}/hessian.csv', delimiter=',')
F = float(next(csv.DictReader(open(f'{S7}/objective_check.csv')))['objective'])
pts.append(('all', 1, 334, F, np.linalg.eigvalsh(H), float('nan')))    # FOCEI block not stored, asymmetry unknown
for d in sorted(glob.glob(f'{R}/hessian_all_rank*'), key=rank_of):
    if rank_of(d) == 1:
        continue
    HF = np.loadtxt(f'{d}/hessian_focei.csv', delimiter=',')
    F = float(next(csv.DictReader(open(f'{d}/objective_check.csv')))['objective'])
    pts.append(('all', rank_of(d), start_of(d), F, np.loadtxt(f'{d}/eigenvalues.csv'), float(np.abs(HF - HF.T).max())))
for row in ('cd95', 'sctl_pa', 'pa_scsh'):
    for d in sorted(glob.glob(f'{R}/hessian_{row}_rank*'), key=rank_of):
        asym = 0.0
        if os.path.exists(f'{d}/hessian_focei.csv'):
            HF = np.loadtxt(f'{d}/hessian_focei.csv', delimiter=',')
            asym = float(np.abs(HF - HF.T).max())
        F = float(next(csv.DictReader(open(f'{d}/objective_check.csv')))['objective'])
        pts.append((row, rank_of(d), start_of(d), F, np.loadtxt(f'{d}/eigenvalues.csv'), asym))
ss = {}
for r in csv.DictReader(open(f'{HERE}/results/hessian_spectrum_sctl_scsh_floor.csv')):
    ss.setdefault(int(r['start']), (float(r['objective']), []))[1].append(float(r['eigenvalue']))
for d in sorted(glob.glob(f'{R}/hessian_sctl_scsh_rank*'), key=rank_of):
    k = start_of(d)
    HF = np.loadtxt(f'{d}/hessian_focei.csv', delimiter=',')
    pts.append(('sctl_scsh', rank_of(d), k, ss[k][0], np.sort(ss[k][1]), float(np.abs(HF - HF.T).max())))

with open(f'{HERE}/results/hessian_spectrum_five_rows_floor.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['row', 'rank', 'start', 'objective', 'n_free', 'index', 'eigenvalue', 'resolved', 'n_resolved', 'asymmetry_max'])
    for row, rank, k, F, ev, asym in pts:
        ev = np.sort(ev); n = int((np.abs(ev) > FLOOR).sum())
        w.writerows([row, rank, k, F, len(ev), i + 1, e, abs(e) > FLOOR, n, asym] for i, e in enumerate(ev))
for row, rank, k, F, ev, asym in pts:
    ev = np.sort(ev)
    print(row, rank, k, f'objective {F:.7f} asymmetry {asym:.3g} min {ev[0]:.3g} nonpos {int((ev <= 0).sum())} '
          f'max {ev[-1]:.5g} resolved {int((np.abs(ev) > FLOOR).sum())} of {len(ev)}')
