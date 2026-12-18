"""Figure 3: propagation of sigma points (SP), Gauss-Hermite (GH) nodes and Monte Carlo (MC) draws (a, b, apoptosis,
PA time course 10) and relative error of the mean and the variance of SP, GH at the node counts of the fits and MC
(c, d, conversion reaction and apoptosis model; log bar axes).
Run from this folder (or any other): python3 plot_figure3.py
Reads  results/conversion/errors_conversion.csv, results/apoptosis/errors_gauss_hermite_sigma_points.csv, results/apoptosis/errors_monte_carlo_*.csv,
       results/apoptosis_exp10/scatter_weighted_start334_10.csv, scatter_gauss_hermite_weighted_start334_10.csv, ../../img/icons/*.png
Writes figures/fig3_sigma_points.pdf, figures/fig3_sigma_points.png, results/summary_errors.csv (per model, method, size and quantity: sets,
       median, 10 and 90 % quantiles, mean; the bars show the mean).
Conversion at the weighted optimum of the weighting comparison
(../../conversion_reaction_model/weighting_unweighted_vs_weighted/results/weighted/parameter_estimate.txt), apoptosis at the
all-data weighted optimum (start 334, ../fits/results/all/parameter_estimate.txt). Bars (c, d): conversion PA mean / SCSH
variance, apoptosis PA time courses 9 and 10 combined. Scatter (a, b): apoptosis experiment 10.
Data are recomputed by run_all.sh. SP: sigma points, GH: Gauss-Hermite, MC: Monte Carlo; PA: population average,
SCSH: single-cell snapshot."""
import os, pathlib
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Patch, FancyArrowPatch
from matplotlib.path import Path
from matplotlib.lines import Line2D
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.ticker import MaxNLocator, LogLocator, NullLocator
from matplotlib.transforms import offset_copy

E = 10                      # apoptosis experiment of the scatter panels (PA time course, 500 ng/ml)
HERE = pathlib.Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE / "figures" / "fig3_sigma_points"
ICONS = HERE.parent.parent / "img" / "icons"
os.makedirs(OUT.parent, exist_ok=True)
GH_FIT = {"conversion": 12 ** 2, "apoptosis": 6 ** 3}   # GH simulations of the fits (12 and 6 nodes per dimension)

errs = pd.concat([pd.read_csv(f) for f in [RES / "conversion/errors_conversion.csv", RES / "apoptosis/errors_gauss_hermite_sigma_points.csv",
                  *[RES / f"apoptosis/errors_monte_carlo_{s}.csv" for s in ("100_1", "1000_3", "10000_5", "50000_9", "50000_10")]]],
                 ignore_index=True)
errs = errs[errs.method != "gh_check"]

# summary table: SP, GH, MC median, 10/90 % quantiles and mean over the independent sets
rows = []
for (model, method, n), g in errs.groupby(["model", "method", "n_sim"]):
    for col in ("err_mean", "err_var"):
        rows.append(dict(model=model, method=method, n_sim=n, quantity=col, sets=len(g), median=g[col].median(),
                         q10=g[col].quantile(0.1), q90=g[col].quantile(0.9), mean=g[col].mean()))
pd.DataFrame(rows).to_csv(RES / "summary_errors.csv", index=False)

# ---------------------------------------------------------------- figure
# Positions are pixels of the figure displayed at 2000 x 973 (11.66 x 5.67 in, 300 dpi).
INK = "#262626"
C_SP, C_MC, C_GH = "#EDB120", ["#F9E7EC", "#EAA3B7", "#DB5E82", "#CC1A4D"], "#0072BD"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
                     "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "xtick.direction": "in", "ytick.direction": "in", "axes.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False})
fig = plt.figure(figsize=(11.66, 5.67))
ax_at = lambda x0, y0, x1, y1: fig.add_axes([x0 / 2000, 1 - y1 / 973, (x1 - x0) / 2000, (y1 - y0) / 973])
icon_apo = plt.imread(ICONS / "icon_apoptosis_small.png"); icon_conv = plt.imread(ICONS / "icon_conversion.png")
def icon(img, x, y, zoom):   # centre of the icon in display pixels
    fig.add_artist(AnnotationBbox(OffsetImage(img, zoom=zoom), (x / 2000, 1 - y / 973), xycoords="figure fraction",
                                  frameon=False))
letter = lambda s, x, y: fig.text(x / 2000, 1 - y / 973, f"({s})", fontsize=14, va="center")
# Arrows are figure artists at zorder -1, drawn before the axes, whose backgrounds are made transparent. Every text
# (axis and tick labels, titles, legends) is drawn later and carries a background box in the figure colour without
# border, so a crossing arrow passes behind the word. Markers (MK) are drawn above the arrows and the grey cloud.
TXT = dict(zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
MK = dict(s=30, marker="D", edgecolors="white", linewidths=0.4, zorder=4)
def boxed(ax):
    ax.patch.set_visible(False)
    for t in [ax.xaxis.label, ax.yaxis.label] + ax.get_xticklabels() + ax.get_yticklabels():
        t.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.5))

# (a), (b) propagation of sigma points and Monte Carlo draws
sc = pd.read_csv(RES / f"apoptosis_exp10/scatter_weighted_start334_{E}.csv")
mc, sp = sc[sc.kind == "mc"], sc[sc.kind == "sp"]
# GH nodes of the fits (6 per dimension over CD95R0, FADD0, p55_0, BID0 = 0), gh_scatter_apoptosis.jl.
# Marker area GH_MIN + GH_AREA * weight (increasing with the weight, minimum so that every node is visible), one
# scale for all panels: in (a) the 36 nodes at each p55_0 location are drawn as one square with their summed weight.
gh = pd.read_csv(RES / f"apoptosis_exp10/scatter_gauss_hermite_weighted_start334_{E}.csv")
gh_loc = gh.groupby("i_p55").agg(b_p55=("b_p55", "first"), b_BID0=("b_BID0", "first"), weight=("weight", "sum"))
GH_MIN = 6                                           # points^2
GH_AREA = (100 - GH_MIN) / gh_loc.weight.max()       # points^2 per unit weight
MK_GH = dict(marker="s", color=C_GH, edgecolors="white", linewidths=0.3, zorder=5)   # above the sigma points
# arrow sources: two nodes of the largest weight, at the inner p55_0 nodes +0.23 and -0.23 (the two large squares)
gh_src = [gh[(gh.i_CD95 == c) & (gh.i_FADD == f) & (gh.i_p55 == k)].iloc[0] for c, f, k in ((3, 4, 4), (4, 3, 3))]
def scale(v):              # power of ten so that the axis runs to between 2 and 20
    e = int(np.floor(np.log10(v)))
    return e - 1 if v / 10 ** e < 2 else e
for row, (lab, pts, col, y0) in enumerate((("a", sp, C_SP, 262), ("b", mc.head(20), C_MC[3], 628))):
    y1 = y0 + 218
    letter(lab, 22, 55 if row == 0 else 570); icon(icon_apo, 90, 50 if row == 0 else 555, 0.17)
    axp = ax_at(130, y0, 402, y1)
    axp.scatter(mc.b_p55, mc.b_BID0, s=7, marker="s", color="0.45", alpha=0.22, lw=0)
    axp.scatter(pts.b_p55, pts.b_BID0, **MK, color=col)
    if row == 0:
        axp.scatter(gh_loc.b_p55, gh_loc.b_BID0, s=GH_MIN + GH_AREA * gh_loc.weight, **MK_GH)
    lim = 1.15 * max(mc.b_p55.abs().max(), mc.b_BID0.abs().max())
    axp.set_xlim(-lim, lim); axp.set_ylim(-lim, lim)
    axp.set_xticks([-1, 0, 1]); axp.set_yticks([-1, 0, 1])
    axp.set_xlabel(r"p55$_0$"); axp.set_ylabel(r"BID$_0$"); boxed(axp)
    axo = []
    # separate y axes for 30 and 60 min, time label where the cloud leaves room (30 min lower right, 60 min upper right)
    SC = {}
    for k, (t, x0, x1, tx, ha) in enumerate(((30, 565, 935, 0.99, "right"), (60, 1070, 1440, 0.99, "right"))):
        ax = ax_at(x0, y0, x1, y1); axo.append(ax)
        ex, ey = scale(mc[f"p30_{t}"].max()), scale(mc[f"p18_{t}"].max()); SX, SY = 10.0 ** ex, 10.0 ** ey; SC[t] = (SX, SY)
        ax.scatter(mc[f"p30_{t}"] / SX, mc[f"p18_{t}"] / SY, s=7, marker="s", color="0.45", alpha=0.22, lw=0)
        ax.scatter(pts[f"p30_{t}"] / SX, pts[f"p18_{t}"] / SY, **MK, color=col)
        if row == 0:
            ax.scatter(gh[f"p30_{t}"] / SX, gh[f"p18_{t}"] / SY, s=GH_MIN + GH_AREA * gh.weight, **MK_GH)
        ax.set_xlim(0, 1.02 * mc[f"p30_{t}"].max() / SX); ax.set_ylim(0, 1.05 * mc[f"p18_{t}"].max() / SY)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True)); ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel(rf"p30 ($\times$ 10$^{ex}$)")
        ax.set_ylabel("p18 + p18i\n" + rf"($\times$ 10$^{ey}$)", labelpad=2, linespacing=1.0); boxed(ax)
        # figure-level text above the arrows (zorder 6 > 5), white box so that no arrow runs through the letters
        fig.text(tx, 0.92, f"Time = {t} min", transform=ax.transAxes, ha=ha, va="center", fontsize=13, **TXT)
    # curved arrows from two parameter points to their observables (dark and light)
    # sources: largest BID0 and largest p55_0 among the shown points whose 30 min output lies in the left 55 % of
    # the plot (Monte Carlo row only), so that the arrows do not cross the time label
    cand = pts if row == 0 else pts[pts.p30_30 / SC[30][0] < 0.55 * axo[0].get_xlim()[1]]
    src = [cand.loc[cand.b_BID0.idxmax()], cand.loc[cand.b_p55.idxmax()]]
    arrows = [(src, col, 22)] + ([(gh_src, C_GH, 34)] if row == 0 else [])
    for r, alpha, acol, dy in [(r, a, c, dy) for rs, c, dy in arrows for r, a in zip(rs, (1.0, 0.45))]:
        # cubic Bezier arrows whose top runs 22 px above the plots, below the texts above them. They pass above the
        # tick and axis labels and descend to the point, from the left (30 min, left of the time label) or steeply (60 min).
        f = lambda ax, xy: fig.transFigure.inverted().transform(ax.transData.transform(xy))
        P0 = f(axp, (r.b_p55, r.b_BID0))
        top = 1 - (y0 - dy) / 973
        P3 = f(axo[0], (r.p30_30 / SC[30][0], r.p18_30 / SC[30][1]))     # 30 min, one cubic arriving from the left
        yc = (top - 0.125 * (P0[1] + P3[1])) / 0.75
        paths = [Path([P0, (P0[0] + 0.25 * (P3[0] - P0[0]), yc), (P3[0] - 0.07, yc), P3], [Path.MOVETO] + [Path.CURVE4] * 3)]
        P3 = f(axo[1], (r.p30_60 / SC[60][0], r.p18_60 / SC[60][1]))     # 60 min, flat top, then down next to the point
        xl = axo[1].get_position().x0                                # descend right of the axis line
        M = (max(P3[0] - 0.03, xl + 0.012), top)
        paths.append(Path([P0, (P0[0] + 0.02, top), (M[0] - 0.1, top), M, (P3[0] - 0.01, top), (P3[0], P3[1] + 0.06), P3],
                          [Path.MOVETO] + [Path.CURVE4] * 6))
        for path in paths:
            fig.add_artist(FancyArrowPatch(path=path,
                                           transform=fig.transFigure, arrowstyle="-|>,head_length=0.6,head_width=0.3",
                                           color=acol, alpha=alpha, lw=1.8, shrinkA=4, shrinkB=7, mutation_scale=10, zorder=-1))
# legend of (a), (b) and the texts above the plots
fig.add_artist(ConnectionPatch((198 / 2000, 1 - 102 / 973), (243 / 2000, 1 - 102 / 973), "figure fraction",
                               "figure fraction", arrowstyle="-|>,head_length=0.5,head_width=0.25", color="k", lw=1.2))
fig.text(253 / 2000, 1 - 102 / 973, "Propagate through model", va="center", **TXT)
for x, c, s, m in ((212, C_MC[3], "Monte Carlo sampling", "D"), (618, C_SP, "Sigma point", "D"), (880, C_GH, "Gauss-Hermite", "s")):
    fig.add_artist(Line2D([x / 2000], [1 - 148 / 973], marker=m, ms=6, color=c, mec="white", mew=0.4, transform=fig.transFigure))
    fig.text((x + 42) / 2000, 1 - 148 / 973, s, va="center", **TXT)
fig.text(192 / 2000, 1 - 201 / 973, "Parameters", va="center", **TXT)
fig.text(895 / 2000, 1 - 201 / 973, "Observables", va="center", **TXT)

# (c), (d) horizontal bars on a log axis
BARS = [("sp", None, C_SP, "Sigma point"), ("gh", None, C_GH, "Gauss-Hermite")] + \
       [("mc", n, c, f"{n} samples") for n, c in zip((100, 1000, 10000, 50000), C_MC)]
def value(df, col, kind, n, model):
    if kind == "sp":
        return df[df.method == "sp"][col].iloc[0]
    if kind == "gh":                                            # node count of the fits
        return df[(df.method == "gh") & (df.n_sim == GH_FIT[model])][col].iloc[0]
    return df[(df.method == "mc") & (df.n_sim == n)][col].mean()   # Monte Carlo, mean over the independent sets
GAP = 2.0
def barpanel(ax, groups, col):
    vals = [[value(df, col, kind, n, model) for kind, n, _, _ in BARS] for _, df, model in groups]
    # log axis: left end at least a factor 3 below the smallest bar
    x0 = 10 ** np.floor(np.log10(np.min(vals) / 3))
    nb = len(BARS); y = 0; centres = []
    for (lab, _, _), v in zip(groups, vals):
        ys = y - np.arange(nb)
        for yy, vv, (_, _, c, _) in zip(ys, v, BARS):
            ax.barh(yy, vv - x0, left=x0, height=0.85, color=c, edgecolor="k", lw=0.5)
        centres.append(ys.mean()); y -= nb + GAP
    ytop, ybot = 0.6, y + GAP - 0.6
    ax.set_ylim(ybot, ytop)
    ax.set_xscale("log"); ax.set_xlim(x0, 1.5 * np.max(vals))
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=4)); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([])
    # group labels rotated left of the axes, meeting in the gap between the groups so that they do not overlap
    ymid = centres[0] - nb / 2 - GAP / 2 + 0.5
    tr = ax.get_yaxis_transform()
    ax.text(-0.15, ymid, groups[0][0], rotation=90, ha="right", va="bottom", multialignment="center", fontsize=12,
            transform=offset_copy(tr, fig=fig, y=2, units="points"))
    ax.text(-0.15, ymid, groups[1][0], rotation=90, ha="right", va="top", fontsize=12,
            transform=offset_copy(tr, fig=fig, y=-2, units="points"))

gc = [("Conversion\nreaction", errs[errs.model == "conversion"], "conversion"), ("Apoptosis", errs[errs.model == "apoptosis"], "apoptosis")]
for lab, col, title, (y0, y1), ly in (("c", "err_mean", "Mean", (290, 478), 55), ("d", "err_var", "Variance", (640, 841), 575)):
    ax = ax_at(1595, y0, 1915, y1)
    barpanel(ax, gc, col)
    ax.set_title(title, fontsize=13, pad=4)
    if lab == "d":
        ax.set_xlabel("Relative error", labelpad=2)
    letter(lab, 1440, ly)
icon(icon_conv, 1550, 72, 0.25); icon(icon_apo, 1660, 50, 0.17)

patch = lambda b: Patch(facecolor=b[2], edgecolor="k", lw=0.5, label=b[3])
# column-major in two columns: Sigma point, 100, 1000 | Gauss-Hermite, 10000, 50000
fig.legend(handles=[patch(BARS[i]) for i in (0, 2, 3, 1, 4, 5)],
           ncol=2, loc="upper left", bbox_to_anchor=(1470 / 2000, 1 - 98 / 973), frameon=False, fontsize=11.5,
           handlelength=1.2, handleheight=0.9, handletextpad=0.3, columnspacing=0.6, labelspacing=0.1, borderpad=0)
fig.savefig(f"{OUT}.pdf"); fig.savefig(f"{OUT}.png", dpi=300)
