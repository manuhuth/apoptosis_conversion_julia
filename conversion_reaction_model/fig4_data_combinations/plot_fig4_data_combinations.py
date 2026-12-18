"""Figure 4: fits of the conversion reaction model to the seven combinations of data types, and relative prediction errors.

(a) Rows: scenarios (1) SCTL+PA+SCSH, (2) PA+SCSH, (3) SCTL+SCSH, (4) SCTL+PA, (5) SCTL, (6) PA, (7) SCSH; columns:
time-lapse data, event data, population-average data, snapshot data. (b) Relative prediction errors over the 100 datasets
of the simulation study (noise factor 1) with the dataset shown in (a) as diamonds.
Reads   data/curves_<SCEN>.csv, data/events_<SCEN>.csv, data/event_percentiles.csv (model curves at the best fits, made by
        curves.jl), the dataset ../../MixedEffectDataIntegration/data/ConversionReaction/simulated_seed20261019,
        the icons ../../img/icons/icon_{sctl,pa,scsh,conversion}.png and the prediction errors of the simulation study
        ../figS4_tableS4_simulation_study/results/errors.csv.
Writes  figures/fig4_data_combinations.pdf and .png, results/summary_errors.csv (relative errors of the shown dataset).
Run     from any directory: python3 plot_fig4_data_combinations.py   (needs numpy, pandas, matplotlib, pillow)
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
def load_icon(path, up=1):
    """Icon as float RGBA/RGB array. up>1 smooths low-resolution sources (Lanczos) so the embedded image stays smooth at any zoom."""
    im = Image.open(path)
    if up > 1:
        if im.mode == "RGBA":   # figures have a white background: composite first, avoids resampling halos of transparent pixels
            bg = Image.new("RGBA", im.size, "white"); bg.alpha_composite(im); im = bg.convert("RGB")
        im = im.resize((im.width * up, im.height * up), Image.LANCZOS)
    return np.asarray(im).astype(float) / 255
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
RES = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)
DATA = ROOT.parent.parent / "MixedEffectDataIntegration/data/ConversionReaction/simulated_seed20261019"
ICONS = ROOT.parent.parent / "img/icons"
STUDY = ROOT.parent / "figS4_tableS4_simulation_study/results"
SCEN = ["SCTL_PA_SCSH", "PA_SCSH", "SCTL_SCSH", "SCTL_PA", "SCTL", "PA", "SCSH"]
SLABEL = [f"({k + 1}) {n}" for k, n in enumerate(["All included", "SCTL left out", "PA left out", "SCSH left out",
                                                   "SCTL only", "PA only", "SCSH only"])]   # SCTL includes the event data
GREY = "0.5"     # artificial data in all panels
C = {"SCTL": "#0072BD", "event": "#0072BD", "PA": "#D95319", "SCSH": "#EDB120", "pred": "#77AC30"}
# panel (c), one colour per scenario, clear of the data-type colours above (no blue, orange, yellow, green)
CSCEN = ["#3B3B3B", "#7E2F8E", "#CC79A7", "#8C564B", "#A2142F", "#3D8C8C", "#999933"]
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
ICON = {k: load_icon(ICONS / f"icon_{k.lower()}.png", 4 if k == "conversion" else 1) for k in ("SCTL", "PA", "SCSH", "conversion")}

sctl = pd.read_csv(f"{DATA}/sctl.csv")
events = pd.read_csv(f"{DATA}/sctl_events.csv")["T"].values
pa = pd.read_csv(f"{DATA}/pa.csv")
scsh = pd.read_csv(f"{DATA}/scsh.csv")
# +-1 likelihood SD of the population moment (sampling standard error and generator noise)
SIGMA_SCSH = 0.001   # likelihood SD of the SCSH data of the package (src/ConversionReaction/data.jl, scsh_data(...; sigma))
ci_pa, ci_scsh = np.hypot(pa.sigma_m, pa.se_m).values, np.hypot(SIGMA_SCSH, scsh.se_C).values
used = lambda sc, d: (d if d != "event" else "SCTL") in sc.split("_")


def rel_err(model, data):
    return np.linalg.norm(model - data) / np.linalg.norm(data)


W = 6.53            # \textwidth of main.tex (472 pt), both figures printed at 1:1
A_ROWS = 2.5 * len(SCEN) / 6   # height of the seven rows of (a) in inches, row height of the six-row figure
# in inches: legend and column titles 0.8, rows of (a), x labels of (a) and legend of (b) 0.65, (b) 1.106,
# x labels, icons and scenario numbers of (b) 0.85. Left of (a) 1.45 for the row icons and the y-axis arrows.
H1 = 0.8 + A_ROWS + 0.65 + 1.106 + 0.85
fig = plt.figure(figsize=(W, H1))
ga = fig.add_gridspec(len(SCEN), 4, hspace=0.14, wspace=0.85, left=1.45 / W, right=0.975,
                      top=1 - 0.8 / H1, bottom=(0.65 + 1.106 + 0.85) / H1)
B_BOX = [0.55 / W, 0.85 / H1, 1 - 0.56 / W, 1.106 / H1]   # axes of (b) in figure fractions


def icon(img, x, y, size):
    """Icon of size inches centred at figure fractions (x, y)."""
    a = fig.add_axes([x - size / 2 / W, y - size / 2 / H1, size / W, size / H1])
    a.imshow(img, interpolation="none"); a.axis("off")  # "none": PDF embeds the full-resolution icon instead of a 100 dpi resample


ROW_AXES = []
YLAB = ["Measurement", "Event time", "Mean of measurement", "Variance of measurement"]
TITLE = ["Time-lapse data", "Event data", "Population-average data\n(mean)", "Snapshot data\n(variance)"]
pct = pd.read_csv(ROOT / "data/event_percentiles.csv").set_index("scenario")
errors = []
TOP = [None] * 4
sctl_mean = sctl.groupby("time").x2.mean()
q = [10, 25, 50, 75, 90]
for i, sc in enumerate(SCEN):
    cu = pd.read_csv(ROOT / f"data/curves_{sc}.csv")
    evf = ROOT / f"data/events_{sc}.csv"
    ev = pd.read_csv(evf if evf.exists() else ROOT / "data/events_PA.csv")["T"].values    # SCSH, PA_SCSH: same as PA
    col = {d: (C[d] if used(sc, d) else C["pred"]) for d in ["SCTL", "event", "PA", "SCSH"]}
    # time-lapse
    ax = fig.add_subplot(ga[i, 0])
    for _, s in sctl.groupby("cell"):
        ax.plot(s.time, s.x2, "--", color=GREY, lw=0.4, marker=".", ms=1.5)
    ax.fill_between(cu.t, cu.sctl_q05, cu.sctl_q95, color=C["SCTL"] if used(sc, "SCTL") else C["pred"], alpha=0.2, lw=0)
    ax.plot(cu.t, cu.sctl_q50, color=col["SCTL"], lw=1)
    ax.set_ylim(-0.2, 3.0); ax.set_yticks([0, 2]); ax.set_xlim(-0.1, 3.05)
    ROW_AXES.append(ax)
    # events
    ax = fig.add_subplot(ga[i, 1])
    b1 = ax.boxplot([events, ev], positions=[1, 2], widths=0.5, whis=(0, 100), showfliers=False)
    for k, c in ((0, GREY), (1, col["event"])):
        for part in ("boxes", "medians"):
            b1[part][k].set_color(c)
        for part in ("whiskers", "caps"):
            for line in b1[part][2 * k:2 * k + 2]: line.set_color(c)
    ax.set_ylim(-0.2, 3.2); ax.set_yticks([0, 2]); ax.set_xticks([1, 2]); ax.set_xticklabels(["Data", "Sim"] if i == len(SCEN) - 1 else [])
    # PA
    ax = fig.add_subplot(ga[i, 2])
    ax.errorbar(pa.time, pa.m, yerr=ci_pa, fmt="o", color=GREY, ms=2, capsize=1.5, lw=0.6)
    ax.plot(cu.t, cu.pa_mean, color=col["PA"], lw=1)
    ax.set_ylim(-0.03, 0.95); ax.set_yticks([0, 0.4, 0.8]); ax.set_xlim(-0.1, 3.05)
    # SCSH
    ax = fig.add_subplot(ga[i, 3])
    ax.errorbar(scsh.time, scsh.C, yerr=ci_scsh, fmt="o", color=GREY, ms=2, capsize=1.5, lw=0.6)
    ax.plot(cu.t, cu.scsh_var, color=col["SCSH"], lw=1)
    top = max((scsh.C + ci_scsh).max(), cu.scsh_var.max())
    tick = float(f"{0.7 * top:.0e}")   # one tick below the top, clear of the row above
    ax.set_ylim(0, 1.1 * top); ax.set_yticks([0, tick]); ax.set_yticklabels(["0", f"{tick:g}"]); ax.set_xlim(-0.1, 3.05)
    for k in range(4):
        a = fig.axes[-4 + k]
        if k != 1: a.set_xticks([0, 1, 2, 3])
        if i < len(SCEN) - 1 and k != 1: a.set_xticklabels([])
        if i == len(SCEN) - 1 and k != 1: a.set_xlabel("Time")
        # Omitted SCTL leaves s, tau and D3 outside the objective. The curves are drawn
        # as for the other rows and marked as not identified (n.i.).
        if not used(sc, "SCTL") and k in (0, 1):
            a.text(0.98, 0.3, "n.i.", transform=a.transAxes, ha="right", va="center", fontsize=7, color="0.35")
        if i == 0: TOP[k] = a
    # relative errors (panel b): population quantities at the data times
    at = lambda col_, t: np.interp(t, cu.t, cu[col_])
    t_sctl = sctl_mean.index.values
    errors += [dict(scenario=sc, data="SCTL", used=used(sc, "SCTL"), relative_error=rel_err(at("sctl_mean", t_sctl), sctl_mean.values)),
               dict(scenario=sc, data="event", used=used(sc, "event"), relative_error=rel_err(pct.loc[sc].values, np.percentile(events, q))),
               dict(scenario=sc, data="PA", used=used(sc, "PA"), relative_error=rel_err(at("pa_mean", pa.time.values), pa.m.values)),
               dict(scenario=sc, data="SCSH", used=used(sc, "SCSH"), relative_error=rel_err(at("scsh_var", scsh.time.values), scsh.C.values))]
errors = pd.DataFrame(errors)
errors["reported"] = ~((~errors.scenario.str.contains("SCTL")) & errors.data.isin(["SCTL", "event"]))
errors.to_csv(RES / "summary_errors.csv", index=False)

handles = [Line2D([], [], color=GREY, ls="--", marker=".", lw=0.6, label="Artificial data"),
           Line2D([], [], color=GREY, marker="|", ls="", label="Standard deviation"),
           Line2D([], [], color=C["SCTL"], label="SCTL, event fitting"), Line2D([], [], color=C["PA"], label="PA fitting"),
           Line2D([], [], color=C["SCSH"], label="SCSH fitting"), Line2D([], [], color=C["pred"], label="Prediction"),
           Patch(color=C["SCTL"], alpha=0.2, label="5th to 95th percentile")]
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.57, 1.0), fontsize=7)

# (b) relative prediction errors over the 100 datasets of the study (f = 1), boxes 25-75 %, whiskers 5-95 %
study = pd.read_csv(f"{STUDY}/errors.csv")
study = study[study.noise_factor == 1]
ax = fig.add_axes(B_BOX)
x, ticks, labels, ni_top = 0, [], [], 0.0
for sc in SCEN:
    for d in ["SCTL", "event", "PA", "SCSH"]:
        r = errors[(errors.scenario == sc) & (errors.data == d)].iloc[0]
        v = study[(study.scenario == sc) & (study.data == d)].relative_error.values
        assert len(v) == 100
        if not r.reported:   # drawn as the identified errors, marked as not identified above the whisker
            ni_top = max(ni_top, np.percentile(v, 95))
            ax.text(x, 1.3 * np.percentile(v, 95), "n.i.", ha="center", va="bottom", fontsize=6.5, color="0.35")
        c = C[d] if r.used else C["pred"]
        b = ax.boxplot(v, positions=[x], widths=0.7, whis=(5, 95), showfliers=False, patch_artist=True)
        b["boxes"][0].set(facecolor=c, edgecolor="black", lw=0.5)   # solid data-type colours
        b["medians"][0].set(color="black", lw=0.8)
        for part in ("whiskers", "caps"):
            for line in b[part]: line.set(color=c, lw=0.8)
        ax.plot(x, r.relative_error, "D", color="black", ms=2.5, zorder=3)
        ticks.append(x); labels.append(d); x += 1
    x += 1
ax.set_yscale("log"); ax.set_ylabel("Relative error")
ax.set_ylim(top=max(ax.get_ylim()[1], 4 * ni_top))   # room for the n.i. labels
ax.set_xticks(ticks); ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=7)
ax.set_xlim(-0.8, x - 1.2)
ax.legend(handles=[Patch(facecolor=C["pred"], edgecolor="black", lw=0.5, label="Prediction"),
                   Line2D([], [], color="black", marker="D", ms=2.5, ls="", label="Dataset of (a)")],
          frameon=False, fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.1, ncol=2)
ax_b = ax


# icons of the included data types, per row of (a) in fixed columns SCTL, PA, SCSH,
# below each group of (b) side by side, with the scenario number used in the text
S_ICON = 0.23
for i, (sc, a) in enumerate(zip(SCEN, ROW_AXES)):
    pos = a.get_position(); yc = (pos.y0 + pos.y1) / 2
    fig.text(0.04 / W, yc, f"({i + 1})", va="center", fontsize=7)
    for j, d in enumerate(["SCTL", "PA", "SCSH"]):
        if used(sc, d):
            icon(ICON[d], (0.38 + j * 0.25) / W, yc, S_ICON)
to_fig = lambda xd: fig.transFigure.inverted().transform(ax_b.transData.transform((xd, 1)))[0]
for k, sc in enumerate(SCEN):
    inc = [d for d in ["SCTL", "PA", "SCSH"] if used(sc, d)]
    xc = to_fig(5 * k + 1.5)
    for j, d in enumerate(inc):
        icon(ICON[d], xc + (j - (len(inc) - 1) / 2) * 0.23 / W, 0.27 / H1, 0.22)
    fig.text(xc, 0.08 / H1, f"({k + 1})", ha="center", va="center", fontsize=7)
# y axes of (a) as one arrow per column over all rows, label left of the arrow
for k in range(4):
    top_ax, bot_ax = fig.axes[k], fig.axes[4 * (len(SCEN) - 1) + k]   # the 28 panels of (a) come first
    xa = top_ax.get_position().x0 - [0.25, 0.25, 0.36, 0.40][k] / W
    y0, y1 = bot_ax.get_position().y0, top_ax.get_position().y1
    fig.add_artist(FancyArrowPatch((xa, y0), (xa, y1 + 0.05 / H1), transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=8, lw=0.9, color="black"))
    fig.text(xa - 0.05 / W, (y0 + y1) / 2, YLAB[k], rotation=90, ha="right", va="center", fontsize=8)
for a, title in zip(TOP, TITLE):
    pos = a.get_position()
    fig.text((pos.x0 + pos.x1) / 2, 1 - .40 / H1, title,
             ha="center", va="top", fontsize=8, fontweight="bold")
fig.text(.01, 1 - .225 / H1, "(a)", fontsize=9)
icon(ICON["conversion"], 0.62 / W, 1 - 0.17 / H1, 0.42)
yb = ax_b.get_position().y1 + .14 / H1
fig.text(.01, yb, "(b)", fontsize=9, va="center")
icon(ICON["conversion"], 0.62 / W, yb, 0.42)
fig.savefig(OUT / "fig4_data_combinations.pdf")
fig.savefig(OUT / "fig4_data_combinations.png", dpi=300)
plt.close(fig)
print("Rendered seven scenarios, 100 datasets per error distribution.")
