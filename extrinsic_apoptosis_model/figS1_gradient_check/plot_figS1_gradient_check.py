"""Figure S1 (gradient check): forward finite differences and central finite differences against ForwardDiff for the
conversion reaction model (a-c) and the extrinsic apoptosis model (d-f): ForwardDiff against forward differences (a, d),
log10 relative error against log10 step (b, e), computation time per dataset (c, f).
Run from this folder (or any other): python3 plot_figS1_gradient_check.py
Reads  results/conversion/*.csv, results/apoptosis/** (benchmark files written by the scripts of run_local.sh),
       ../../img/icons/icon_apoptosis_small.png, icon_conversion.png
Writes figures/figS1_gradient_check.pdf, .png and results/summary_accuracy.csv, results/summary_timing.csv (relative
errors and times per dataset, method and step; central differences are in the csv files but not plotted)."""
import glob, os, pathlib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
os.chdir(HERE)          # all paths below are relative to this folder
os.makedirs("figures", exist_ok=True)
ICONS = HERE.parent.parent / "img" / "icons"

C = {"SCTL": "#0072BD", "PA": "#D95319", "SCSH": "#EDB120"}
LABEL = {"SCTL": "Single cell time-lapse data", "PA": "Population average data", "SCSH": "Snapshot data"}
METHODS = ["finite_forward", "finite_central", "forwarddiff"]
MLABEL = {"finite_forward": "forward finite differences", "finite_central": "central finite differences",
          "forwarddiff": "ForwardDiff"}
ALPHA = {"finite_forward": 0.3, "finite_central": 0.6, "forwarddiff": 1.0}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
rel = lambda g, r: np.linalg.norm(g - r) / np.linalg.norm(r)
FLOOR = 1e-16

# ---------------------------------------------------------------- conversion reaction model
cg = pd.read_csv("results/conversion/conversion_gradients.csv")
cf = pd.read_csv("results/conversion/conversion_fd.csv")
ct = pd.read_csv("results/conversion/conversion_timing.csv")
ct = ct[ct.method.isin(METHODS)]
acc = []
for d in ["SCTL", "PA", "SCSH"]:
    g = cg[cg.data == d].sort_values("entry")
    for m in ["forwarddiff"]:
        acc.append(dict(model="conversion", dataset=d, data=d, method=m, h=np.nan, rel_error=rel(g[m].values, g.reference.values)))
    for h, s in cf[cf.data == d].groupby("h"):
        s = s.sort_values("entry")
        acc.append(dict(model="conversion", dataset=d, data=d, method="finite_forward", h=h,
                        rel_error=rel(((s.F_plus - s.F0) / h).values, g.reference.values)))
        acc.append(dict(model="conversion", dataset=d, data=d, method="finite_central", h=h,
                        rel_error=rel(((s.F_plus - s.F_minus) / (2 * h)).values, g.reference.values)))

# ---------------------------------------------------------------- extrinsic apoptosis model
DTYPE = {**{e: "SCTL" for e in range(1, 9)}, 9: "PA", 10: "PA", 11: "PA", 12: "PA", 13: "SCSH", 14: "SCSH"}
grad, fd, times = {}, {}, []
for e in range(1, 9):
    m0 = pd.read_csv(f"results/apoptosis/sctl_methods_e{e}_tight0.csv")
    m1 = pd.read_csv(f"results/apoptosis/sctl_methods_e{e}_tight1.csv")
    # high-accuracy reference: augmented forward-sensitivity solve at the tight settings (Vern9, 1e-14, 1e-13),
    # checked against Richardson central differences (experiments 1, 5) and NoLimits ForwardDiff at the same settings
    grad[e] = dict(reference=m1.sensitivity.values, check_forwarddiff_tight=m1.forwarddiff.values,
                   forwarddiff=m0.forwarddiff.values)
    fd[e] = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"results/apoptosis/fd_sctl_e{e}_tight0_h*.csv"))])
    s = pd.read_csv(f"results/apoptosis/sctl_summary_e{e}_tight0.csv").iloc[0]
    t = pd.read_csv(f"results/apoptosis/fd_timing_e{e}.csv").iloc[0]
    times.append(dict(model="apoptosis", dataset=e, data="SCTL", finite_forward=t.time_finite_forward,
                      finite_central=t.time_finite_central, forwarddiff=s.time_forwarddiff))
for d in range(9, 15):
    m = pd.read_csv(f"results/apoptosis/pa_scsh_methods_gauss_hermite_d{d}.csv")
    # reference: ForwardDiff at the tight settings (time courses, checked by Richardson differences), closed form (t = 0, SCSH)
    grad[d] = dict(reference=m.reference.values, forwarddiff=m.forwarddiff.values, richardson=m.richardson.values)
    fd[d] = pd.read_csv(f"results/apoptosis/fd_pa_scsh_gauss_hermite_d{d}.csv")
summ = pd.concat([pd.read_csv(p) for p in sorted(glob.glob("results/apoptosis/pa_scsh_summary_gauss_hermite_*.csv"))])
for _, r in summ.iterrows():
    times.append(dict(model="apoptosis", dataset=int(r.dataset), data=DTYPE[int(r.dataset)],
                      finite_forward=r.time_finite_forward, finite_central=r.time_finite_central,
                      forwarddiff=r.time_forwarddiff))
for d in range(1, 15):
    g = grad[d]
    for m in ["forwarddiff", "check_forwarddiff_tight"]:
        if m not in g or np.isnan(g[m]).any():
            continue
        acc.append(dict(model="apoptosis", dataset=d, data=DTYPE[d], method=m, h=np.nan, rel_error=rel(g[m], g["reference"])))
    for h, s in fd[d].groupby("h"):
        s = s.sort_values("entry")
        if len(s) != 35:
            print(f"dataset {d}, step {h}: {len(s)} of 35 entries, left out")
            continue
        acc.append(dict(model="apoptosis", dataset=d, data=DTYPE[d], method="finite_forward", h=h,
                        rel_error=rel(((s.F_plus - s.F0) / h).values, g["reference"])))
        acc.append(dict(model="apoptosis", dataset=d, data=DTYPE[d], method="finite_central", h=h,
                        rel_error=rel(((s.F_plus - s.F_minus) / (2 * h)).values, g["reference"])))
# Richardson check of the SCTL reference (experiments with tight central differences)
for e in range(1, 9):
    files = sorted(glob.glob(f"results/apoptosis/fd_sctl_e{e}_tight1_h*.csv"))
    if not files:
        continue
    f = pd.concat([pd.read_csv(p) for p in files])
    D = {h: s.sort_values("entry") for h, s in f.groupby("h")}
    if len(D) == 2 and all(len(s) == 35 for s in D.values()):
        c = {h: ((s.F_plus - s.F_minus) / (2 * h)).values for h, s in D.items()}
        r = (4 * c[5e-4] - c[1e-3]) / 3
        acc.append(dict(model="apoptosis", dataset=e, data="SCTL", method="check_richardson_tight", h=np.nan, rel_error=rel(r, grad[e]["reference"])))
for d in (9, 10):
    acc.append(dict(model="apoptosis", dataset=d, data="PA", method="check_richardson_tight", h=np.nan,
                    rel_error=rel(grad[d]["richardson"], grad[d]["reference"])))
for d in (9, 10, 11, 12):
    m = pd.read_csv(f"results/apoptosis/pa_scsh_methods_sigma_points_d{d}.csv")
    f = pd.read_csv(f"results/apoptosis/fd_pa_scsh_sigma_points_d{d}.csv")
    for meth in ("forwarddiff",):
        acc.append(dict(model="apoptosis_sigma_points", dataset=d, data="PA", method=meth, h=np.nan,
                        rel_error=rel(m[meth].values, m.reference.values)))
    for h, q in f.groupby("h"):
        q = q.sort_values("entry")
        acc.append(dict(model="apoptosis_sigma_points", dataset=d, data="PA", method="finite_forward", h=h,
                        rel_error=rel(((q.F_plus - q.F0) / h).values, m.reference.values)))
        acc.append(dict(model="apoptosis_sigma_points", dataset=d, data="PA", method="finite_central", h=h,
                        rel_error=rel(((q.F_plus - q.F_minus) / (2 * h)).values, m.reference.values)))
acc = pd.DataFrame(acc)
acc.to_csv("results/summary_accuracy.csv", index=False)

times = pd.DataFrame(times).sort_values("dataset")
ctw = ct.pivot(index="data", columns="method", values="seconds").reindex(["SCTL", "PA", "SCSH"]).reset_index()
ctw.insert(0, "model", "conversion"); ctw.insert(1, "dataset", ctw.data)
timing = pd.concat([ctw, times], ignore_index=True)
tot = timing.groupby(["model", "data"])[METHODS].sum().reset_index()
tot["dataset"] = "total " + tot.data
alltot = timing.groupby("model")[METHODS].sum().reset_index()
alltot["data"] = "all"; alltot["dataset"] = "total"
pd.concat([timing, tot, alltot], ignore_index=True).to_csv("results/summary_timing.csv", index=False)

# ---------------------------------------------------------------- figure
# Only forward finite differences and ForwardDiff (forward-mode automatic differentiation) are plotted. Central
# differences stay in the summary csvs.
# Positions are pixels of the figure displayed at 2000 x 1551 (11.68 x 9.06 in, 300 dpi).
from matplotlib.patches import ConnectionPatch, Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.ticker import LogLocator, NullFormatter

INK = "#262626"
AD = "Forward-mode automatic\ndifferentiation"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "xtick.labelsize": 10, "ytick.labelsize": 10,
                     "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                     "ytick.right": True, "axes.linewidth": 0.6, "axes.spines.top": True, "axes.spines.right": True, "axes.unicode_minus": False})
GREY = "#7F7F7F"
light = lambda c: tuple(0.3 * np.array(matplotlib.colors.to_rgb(c)) + 0.7)      # light bar = 30 % colour on white
fig = plt.figure(figsize=(11.68, 9.06))
ax_at = lambda x0, y0, x1, y1: fig.add_axes([x0 / 2000, 1 - y1 / 1551, (x1 - x0) / 2000, (y1 - y0) / 1551])
icon_apo = plt.imread(ICONS / "icon_apoptosis_small.png"); icon_conv = plt.imread(ICONS / "icon_conversion.png")
def icon(img, x, y, zoom):
    fig.add_artist(AnnotationBbox(OffsetImage(img, zoom=zoom), (x / 2000, 1 - y / 1551), xycoords="figure fraction", frameon=False))
def letter(s, x, y):
    fig.text(x / 2000, 1 - y / 1551, f"({s})", fontsize=13, va="center")


def scatter(ax, rows, h, ms=9):
    """rows: list of (data type, gradients dict, fd frame). x = forward differences with step h, y = ForwardDiff."""
    for d, g, f in rows:
        s = f[np.isclose(f.h, h)].sort_values("entry")
        ax.plot(((s.F_plus - s.F0) / h).values, g["forwarddiff"], "o", mfc="none", mec=C[d], ms=ms, mew=1.5)


def diagonal(ax, lim):
    ax.plot([-lim, lim], [-lim, lim], "--", color="grey", lw=0.6, zorder=0)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)


def error_lines(ax, model, datasets):
    """log10 of the relative error of forward finite differences against log10 of the step, linear axes"""
    a = acc[(acc.model == model) & (acc.method == "finite_forward")]
    for ds in datasets:
        q = a[a.dataset == ds].sort_values("h")
        ax.plot(np.log10(q.h), np.log10(np.maximum(q.rel_error, FLOOR)), "-", color=C[q.data.iloc[0]], lw=1.2)
    ax.set_xlim(-10, 0); ax.set_ylim(-10, 5)
    ax.set_xticks([-10, -5, 0]); ax.set_yticks([-10, -5, 0, 5])
    ax.set_xlabel("Log (step size)"); ax.set_ylabel("Log (relative error)")


def bars(ax, frame, w=0.25):
    for i, (_, r) in enumerate(frame.iterrows()):
        ax.bar(i + 1 - 0.14, r.finite_forward, w, color=light(C.get(r.data, GREY)), edgecolor="k", lw=0.5)
        ax.bar(i + 1 + 0.14, r.forwarddiff, w, color=C.get(r.data, GREY), edgecolor="k", lw=0.5)
    ax.set_yscale("log"); ax.set_xticks(range(1, len(frame) + 1)); ax.set_xlim(0.4, len(frame) + 0.6)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Dataset", labelpad=2); ax.set_ylabel("Computation time (s)")


# (a) to (c) conversion reaction model
ax = ax_at(318, 63, 718, 396)
scatter(ax, [(d, dict(forwarddiff=cg[cg.data == d].sort_values("entry").forwarddiff.values), cf[cf.data == d])
             for d in ["SCTL", "PA", "SCSH"]], 1e-4)
diagonal(ax, 12); ax.set_xticks([-10, -5, 0, 5, 10]); ax.set_yticks([-10, -5, 0, 5, 10])
ax.set_xlabel("Forward finite difference"); ax.set_ylabel(AD, fontsize=11, labelpad=2)
ax = ax_at(862, 63, 1248, 396); error_lines(ax, "conversion", ["SCTL", "PA", "SCSH"])
# conversion: datasets 1 to 3 and their total in a neutral grey
ax = ax_at(1410, 63, 1793, 396)
bars(ax, pd.concat([ctw, pd.DataFrame([dict(data="all", **ctw[METHODS].sum())])], ignore_index=True))
ax.set_xticklabels(["1", "2", "3", "Total"])
ax.set_ylim(1e-5, 1e1); ax.yaxis.set_major_locator(LogLocator(base=100))
for lab, x in (("a", 165), ("b", 740), ("c", 1283)):
    letter(lab, x, 20); icon(icon_conv, x + 110, 22, 0.25)

# (d) extrinsic apoptosis model, zoom as a separate box
ax = ax_at(337, 567, 711, 900)
scatter(ax, [(DTYPE[d], grad[d], fd[d]) for d in range(1, 15)], 1e-2)
diagonal(ax, 1400); ax.set_xticks([-1000, 0, 1000]); ax.set_yticks([-1000, 0, 1000])
ax.set_xlabel("Forward finite difference"); ax.set_ylabel(AD, fontsize=11, labelpad=2)
Z = 28
axz = ax_at(826, 590, 1143, 876)
scatter(axz, [(DTYPE[d], grad[d], fd[d]) for d in range(1, 15)], 1e-2)
diagonal(axz, Z); axz.set_xticks([-20, 0, 20]); axz.set_yticks([-20, 0, 20])
for s in axz.spines.values():
    s.set_linewidth(1.5); s.set_color("k")
ax.add_patch(Rectangle((-Z, -Z), 2 * Z, 2 * Z, fill=False, ec="k", lw=1.5, zorder=4))
for ya, yb in ((Z, 1), (-Z, 0)):
    fig.add_artist(ConnectionPatch((Z, ya), (0, yb), "data", "axes fraction", axesA=ax, axesB=axz, color="k", lw=1.5))
ax = ax_at(1321, 567, 1792, 900); error_lines(ax, "apoptosis", list(range(1, 15)))
letter("d", 165, 510); icon(icon_apo, 255, 515, 0.19)
letter("e", 1188, 510); icon(icon_apo, 1275, 515, 0.19)

# (f) computation time for the 14 datasets
ax = ax_at(283, 1090, 1425, 1447); bars(ax, times)
ax.set_ylim(1e-6, 1e2); ax.yaxis.set_major_locator(LogLocator(base=10, numticks=20))
letter("f", 165, 1025); icon(icon_apo, 255, 1020, 0.19)

# legend
h = [Line2D([], [], color=C[d], marker="o", mfc="none", ms=8, mew=1.5, lw=1.5, label=LABEL[d]) for d in C]
h += [Patch(facecolor=light(C["PA"]), edgecolor="k", lw=0.5, label="Forward finite difference"),
      Patch(facecolor=C["PA"], edgecolor="k", lw=0.5, label=AD)]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(1440 / 2000, 1 - 1085 / 1551), frameon=False, fontsize=12,
           handlelength=2.0, handletextpad=0.4, labelspacing=0.3, borderpad=0)
fig.savefig("figures/figS1_gradient_check.pdf")
fig.savefig("figures/figS1_gradient_check.png", dpi=300)
print(acc.pivot_table(index=["model", "dataset"], columns="method", values="rel_error", aggfunc="min").to_string())
