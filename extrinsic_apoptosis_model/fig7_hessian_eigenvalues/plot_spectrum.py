# Figure 7: Hessian eigenvalue spectra of the apoptosis model, five data combinations x 10 starts (n = 35 parameters in
# every row), from results/hessian_spectrum_five_rows_floor.csv. Counting rule: eigenvalues < 1e-5 on the signed values.
# The Hessians of cd95 and pa_scsh are 30 x 30 (the 5 parameters that do not enter their objective are fixed).
# In the 35 x 35 Hessian these 5 parameters have zero rows and columns, so they add 5 exact zero eigenvalues,
# and the count of these two rows is (eigenvalues < 1e-5 of the 30 x 30 Hessian) + 5.
# (a) left, number of eigenvalues < 1e-5 (negative ones included) per start, black bar at the median.
# (a) right, density of log10 lambda over the eigenvalues > 1e-5 per start, black dashed median of the row,
#     grey dashed median of the all-data row in the other rows.
# (b) median of the eigenvalues > 1e-5 per start (rank order), row colours.
# Icons: ../../img/icons/ (relative to this folder).
# Reads  results/hessian_spectrum_five_rows_floor.csv (written by spectrum_five_rows.py), ../../img/icons/icon_*.png
# Writes figures/fig7_hessian_spectrum_five_rows.pdf and .png
#   python3 plot_spectrum.py   (from this folder or any other)
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from PIL import Image
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})   # text close to caption size at \textwidth (6.3 in), TrueType fonts


def load_icon(path, up=1):
    """Icon as float array. up>1 enlarges low-resolution sources (Lanczos) so the embedded image stays smooth at any zoom.
    The cell icon (RGBA) is composited on white and its left, right and bottom edges, where the cell is cut off by the
    image border, fade to white over 30 source pixels and near-white background pixels become pure white, so that no rectangular edge remains."""
    im = Image.open(path)
    if up > 1:
        if im.mode == "RGBA":
            bg = Image.new("RGBA", im.size, "white"); bg.alpha_composite(im); im = bg.convert("RGB")
        im = im.resize((im.width * up, im.height * up), Image.LANCZOS)
        a = np.asarray(im).astype(float) / 255
        if path.endswith("icon_apoptosis.png"):
            h, w = a.shape[:2]; yy, xx = np.mgrid[0:h, 0:w]
            d = np.minimum(np.minimum(xx, w - 1 - xx), h - 1 - yy) / (30.0 * up)
            t = np.clip(d, 0, 1); wgt = t * t * (3 - 2 * t)
            a = 1 - (1 - a) * wgt[..., None]
            m = a.min(axis=2, keepdims=True); u = np.clip((m - 0.90) / 0.04, 0, 1)   # near-white background tint to pure white
            a = a * (1 - u) + u
        return a
    return np.asarray(im).astype(float) / 255


HERE = Path(__file__).resolve().parent
ICON_DIR = HERE.parent.parent / "img" / "icons"
THR = 1e-5
N_ALL = 35   # parameters of the full model, 35 - n_free exact zero eigenvalues are added to the count
# scenario numbers of Fig. 5 (rows top to bottom: all, SCTL left out, PA left out, SCSH left out, WT SCTL/PA left out)
NUM = {"all": 1, "pa_scsh": 2, "sctl_scsh": 3, "sctl_pa": 4, "cd95": 5}
ROWS = [("all", "SCTL PA SCSH", "", "#666666"), ("cd95", "SCTL PA SCSH", "without WT", "#4d99b3"),
        ("sctl_pa", "SCTL PA", "", "#edb120"), ("sctl_scsh", "SCTL SCSH", "", "#d95319"),
        ("pa_scsh", "PA SCSH", "", "#2d6c96")]
ICON = {k: load_icon(str(ICON_DIR / f"icon_{k.lower()}.png"), 4 if k == "apoptosis" else 1) for k in ("SCTL", "PA", "SCSH", "apoptosis")}
data = list(csv.DictReader(open(HERE / "results" / "hessian_spectrum_five_rows_floor.csv")))
ev, nfree = {}, {}
for r in data:
    ev.setdefault(r["row"], {}).setdefault(int(r["rank"]), []).append(float(r["eigenvalue"]))
    nfree[r["row"]] = int(r["n_free"])
res = {k: {rk: np.array([e for e in v if e > THR]) for rk, v in d.items()} for k, d in ev.items()}
assert all(len(res[k]) == 10 for k, *_ in ROWS)
assert all(len(v) == nfree[k] for k in ev for v in ev[k].values())
med_row = {k: 10 ** np.median([np.median(np.log10(x)) for x in res[k].values()]) for k, *_ in ROWS}

fig, axs = plt.subplots(5, 4, figsize=(6.3, 6.3), gridspec_kw=dict(width_ratios=[1.0, 0.5, 1.4, 1.0]))
x = np.linspace(-8, 8, 800)   # wide enough that the KDE tails reach ~0 inside the axes
for i, (k, types, note, col) in enumerate(ROWS):
    ai, a0, a1, a2 = axs[i]
    ai.set(xlim=(-0.8, 3), ylim=(0, 1.2), aspect="equal"); ai.axis("off")
    ai.annotate(f"({NUM[k]})", xy=(0.04, 0.6), xytext=(-4, 0), textcoords="offset points", ha="right", va="center", fontsize=8, annotation_clip=False)   # scenario number as in Figs 4 to 6
    for j, t in enumerate(("SCTL", "PA", "SCSH")):
        if t in types.split():
            ai.imshow(ICON[t], extent=(j + 0.04, j + 0.96, 0.15, 1.07), interpolation="none")
        if i == 0:
            ai.text(j + 0.5, 1.25, t, rotation=40, ha="left", va="bottom", fontsize=8)
    if note:
        ai.text(1.5, 0.02, note, ha="center", va="top", fontsize=8)
    ranks = sorted(res[k])
    n_un = [N_ALL - len(res[k][rk]) for rk in ranks]
    a0.plot([-0.4, 0.4], [np.median(n_un)] * 2, "k-", lw=2)
    a0.plot(np.zeros(len(n_un)), n_un, "o", color=col, ms=3.5, zorder=3, clip_on=False)
    a0.set(xlim=(-1, 1), ylim=(-0.8, 15), yticks=range(0, 16, 5), xticks=[])
    for rk in ranks:
        a1.plot(10 ** x, gaussian_kde(np.log10(res[k][rk]), bw_method="silverman")(x), color=col, lw=0.7)
    if k != "all":
        a1.axvline(med_row["all"], color="0.6", ls="--", lw=1.5)
    a1.axvline(med_row[k], color="k", ls="--", lw=1.5)
    a1.set(xscale="log", xlim=(1e-8, 1e8), ylim=(0, 0.5), xticks=[1e-8, 1e-4, 1, 1e4, 1e8])
    a2.barh(np.arange(len(ranks))[::-1], [np.median(res[k][rk]) for rk in ranks], color=col, height=0.85)
    a2.set(xscale="log", xlim=(1, 50), xticks=[1, 10], yticks=[])
    for a in (a0, a1, a2):
        a.spines[["top", "right"]].set_visible(False)
        if i < 4:
            a.set_xticklabels([])
axs[2, 1].set_ylabel("Number of eigenvalues $\\!< 10^{-5}$")
axs[2, 2].set_ylabel("Probability density function")
axs[4, 2].set_xlabel("Eigenvalue")
axs[4, 3].set_xlabel("Eigenvalue")
axs[2, 3].set_ylabel("Best 10 runs (rank 1 at top)")
fig.tight_layout(pad=0.3, rect=(0, 0.09, 1, 0.925))
for lab, ax in (("(a)", axs[0, 0]), ("(b)", axs[0, 3])):
    x0 = ax.get_position().x0
    fig.text(x0, 0.985, lab, fontsize=10, va="top")
    fig.add_axes([x0 + 0.05, 0.925, 0.07, 0.07]).imshow(ICON["apoptosis"], interpolation="none"); fig.axes[-1].axis("off")
SN = {"all": "All included", "pa_scsh": "SCTL left out", "sctl_scsh": "PA left out", "sctl_pa": "SCSH left out", "cd95": "WT SCTL/PA left out"}
order = sorted(ROWS, key=lambda r: NUM[r[0]])
fig.legend(handles=[plt.Line2D([], [], color=r[3], lw=2, label=f"({NUM[r[0]]}) {SN[r[0]]}") for r in order]
           + [plt.Line2D([], [], lw=0, label=" ")] + [plt.Line2D([], [], color="k", ls="--", lw=1.5, label="Median"), plt.Line2D([], [], color="0.6", ls="--", lw=1.5, label="Median of all data")],
           loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=7.5, handlelength=1.6, columnspacing=1.0, labelspacing=0.25)
for ext in ("pdf", "png"):
    fig.savefig(HERE / "figures" / f"fig7_hessian_spectrum_five_rows.{ext}", dpi=300)
for k, *_ in ROWS:
    m = [np.median(res[k][rk]) for rk in sorted(res[k])]
    n = [N_ALL - len(res[k][rk]) for rk in sorted(res[k])]
    print(f"{k:10s} n_free {nfree[k]}, count < 1e-5 of {N_ALL} min/median/max {min(n)}/{np.median(n):g}/{max(n)} "
          f"(per start {n}), row median {med_row[k]:.2f}, per-start medians {min(m):.2f} to {max(m):.2f}")
