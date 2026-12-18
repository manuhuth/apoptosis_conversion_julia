"""Figure S3 (outer multistart diagnostics) from saved final objectives and parameter vectors. No fits or model evaluations.

(a) conversion reaction model: 200 starts of the fit to all three data types (../../conversion_reaction_model/fits/results/SCTL_PA_SCSH/starts.csv).
(b) extrinsic apoptosis model: 600 starts of the weighted all-data multistart (data/apoptosis_multistart_objectives.tsv,
    final vectors of the 596 completed starts in data/apoptosis_parameters.csv, labels in data/apoptosis_labels.json).
Left, all and top-10 final objective values in increasing order (waterfall), right, the final parameter values of all
runs as a parallel plot with the optimization bounds (blue dashed) and a zoom panel with the deviations of the red runs
from the best estimate. Colouring: runs are grouped in increasing objective order into intervals of width 0.01
starting at the first run of each interval. The group of the best run is red, other groups with more than one run get
one colour each, single runs are grey (darker for smaller objective). Runs that ended at the penalty value 1e10 are
failed runs and not shown. Stopped apoptosis runs (last iterate, no parameter vector) are black crosses in the waterfall.

    python3 plot_figS3_multistart_waterfalls.py              (from any folder)
Writes figures/figS3_multistart_conversion.pdf, .png (a), figures/figS3_multistart_apoptosis.pdf, .png (b) and
results/conversion_objectives.csv, results/apoptosis_objectives.csv, results/summary.csv.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"      # csv files
OUT = ROOT / "figures"      # figure files
RES.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
TOL = 0.01          # width of the colouring interval
PENALTY = 1e10      # objective value of failed runs
plt.rcParams.update({"font.size": 7.5})
RED, BOUND = "red", "blue"
GROUP_COLOURS = ["#E8D300", "#1FB5AD", "#3B2CA8", "#2CA02C", "#FF7F0E", "#9467BD", "#8C564B", "#E377C2",
                 "#17BECF", "#BCBD22"]   # yellow, cyan, dark blue, then further colours


def groups(F):
    """Interval groups of width TOL in increasing order of F (sorted input), group 0 contains the best run."""
    g, start, k = np.empty(len(F), int), F[0], 0
    for i, f in enumerate(F):
        if f - start > TOL:
            k, start = k + 1, f
        g[i] = k
    return g


def colours(g):
    sizes = np.bincount(g)
    multi = [k for k in range(1, len(sizes)) if sizes[k] > 1]
    cmap = {k: GROUP_COLOURS[n % len(GROUP_COLOURS)] for n, k in enumerate(multi)}
    grey = np.linspace(0.35, 0.85, len(g))   # single runs, darker for smaller objective
    return [RED if k == 0 else cmap.get(k, str(round(grey[i], 3))) for i, k in enumerate(g)]


def render(model, letter, objectives, parameters, labels, lb, ub, n_fixed, height, label_width):
    objectives = objectives.copy()
    objectives["objective"] = pd.to_numeric(objectives.objective, errors="coerce")
    assert np.isfinite(objectives.objective).all()
    ordered = objectives.sort_values(["objective", "start"]).reset_index(drop=True)
    ordered["rank"] = np.arange(1, len(ordered) + 1)
    ordered["gap"] = ordered.objective - ordered.objective.iloc[0]
    ordered["failed"] = ordered.objective >= PENALTY
    shown = ordered[~ordered.failed].copy()
    shown["group"] = groups(shown.objective.to_numpy())
    shown["colour"] = colours(shown.group.to_numpy())
    ordered = ordered.merge(shown[["start", "group", "colour"]], on="start", how="left")
    ordered.to_csv(RES / f"{model}_objectives.csv", index=False)
    done = shown.status == "done"
    pcols = [f"xi_{j + 1}" for j in range(len(labels))]
    par = shown[done].drop(columns=pcols, errors="ignore").merge(parameters[["start"] + pcols], on="start", how="left", validate="one_to_one")
    assert not par[pcols].isna().any().any() and len(par) == done.sum()
    X = par[pcols].to_numpy(float)
    assert np.all(X >= lb - 1e-6) and np.all(X <= ub + 1e-6), "estimate outside the bounds"
    assert par.start.iloc[0] == shown.start.iloc[0], "best run without parameter vector"
    red = (par.group == 0).to_numpy()
    delta = X[red] - X[0]

    W = 6.3   # native width = text width, text 6.5 to 8 pt at print size
    fig = plt.figure(figsize=(W, height))
    top = 1 - 0.5 / height
    bottom = 0.45 / height
    gl = fig.add_gridspec(2, 1, hspace=1.25, left=0.75 / W, right=1.95 / W, bottom=bottom, top=top)
    gr = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0], wspace=0.06, left=(2.0 + label_width) / W,
                          right=1 - 0.3 / W, bottom=bottom, top=top)
    # waterfall, all runs (failed runs not shown)
    ax = fig.add_subplot(gl[0])
    e = int(np.floor(np.log10(shown.objective.abs().max())))   # axis in units of 10^e
    e = e if e >= 3 else 0
    Fs = shown.objective / 10.0 ** e
    ax.plot(shown["rank"], Fs, color="0.85", lw=0.8, zorder=1)
    ax.scatter(shown.loc[done, "rank"], Fs[done], s=10, facecolors="none",
               edgecolors=shown.loc[done, "colour"], lw=0.7, zorder=2)
    if (~done).any():
        ax.scatter(shown.loc[~done, "rank"], Fs[~done], marker="x", s=14, c="black", lw=0.8, zorder=3)
    ax.set(xlabel="Start", ylabel="Objective function value" + (f"\n($\\times 10^{{{e}}}$)" if e else ""),
           title="All estimates")
    ax.title.set_fontweight("bold"); ax.title.set_fontsize(8)
    # top 10
    ax = fig.add_subplot(gl[1])
    t10 = shown.head(10)
    ax.plot(t10["rank"], t10.objective, color="0.85", lw=0.8, zorder=1)
    ax.scatter(t10["rank"], t10.objective, s=14, facecolors="none", edgecolors=t10.colour, lw=0.8, zorder=2)
    lo, hi = t10.objective.min(), t10.objective.max()
    half = max(0.55 * (hi - lo), 0.05)    # flat top 10 (one group) drawn in a window of +-0.05
    ax.set_ylim((lo + hi) / 2 - half, (lo + hi) / 2 + half)
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.set(xlabel="Start", ylabel="Objective function value", title="Top 10 estimates", xticks=[2, 4, 6, 8, 10])
    ax.title.set_fontweight("bold"); ax.title.set_fontsize(8)
    # parallel plot, all runs with final parameter vectors, bounds dashed
    y = np.arange(len(labels))
    ax = fig.add_subplot(gr[0])
    order = np.argsort(-par.objective.to_numpy())               # worst first, red runs last
    order = np.r_[order[~red[order]], order[red[order]]]
    for i in order:
        c = par.colour.iloc[i]
        ax.plot(X[i], y, "-o", color=c, lw=0.6 if c != RED else 0.9, ms=2, mfc="none", mew=0.5,
                alpha=1 if c == RED else 0.6)
    ax.plot(lb, y, "--", color=BOUND, lw=1.2)
    ax.plot(np.where(np.isfinite(ub), ub, np.nan), y, "--", color=BOUND, lw=1.2)
    xmin, xmax = X.min(), X.max()
    pad = 0.04 * (xmax - xmin)
    ax.set_xlim(xmin - pad, xmax + pad)                 # data-dependent axis
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=6.0 if len(labels) > 10 else 7.5)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.axhline(n_fixed - 0.5, color="black", lw=0.6)
    ax.set(xlabel="Parameter value", title="Estimated parameters")
    ax.title.set_fontweight("bold"); ax.title.set_fontsize(8)
    ax_par = ax
    # zoom: red runs (within 0.01 of the best), deviation from the best estimate
    ax = fig.add_subplot(gr[1], sharey=ax_par)
    lim = max(np.abs(delta).max(), 1e-12) * 1.08
    e = int(np.floor(np.log10(lim))) if lim < 1e-2 else 0   # small deviations shown in units of 10^e
    for d in delta[::-1] / 10.0 ** e:
        ax.plot(d, y, "-o", color=RED, lw=0.5, ms=1.8, mfc="none", mew=0.4, alpha=0.5)
    ax.axvline(0, color="black", ls=":", lw=0.7)
    ax.set_xlim(-lim / 10.0 ** e, lim / 10.0 ** e)
    ax.tick_params(labelleft=False)
    ax.axhline(n_fixed - 0.5, color="black", lw=0.6)
    ax.set(xlabel="Deviation from best estimate" + (f" ($\\times 10^{{{e}}}$)" if e else ""), title="Red runs, zoom")
    ax.title.set_fontweight("bold"); ax.title.set_fontsize(8)
    for yy, txt in (((n_fixed - 0.5) / 2, "Fixed effects"), ((n_fixed + len(labels) - 0.5) / 2, "Random effects")):
        ax.text(1.03, yy, txt, transform=ax.get_yaxis_transform(), rotation=90, ha="left", va="center", fontsize=6.5)
    # legend in its own row above the panels, panel letter left
    handles = [Line2D([], [], marker="o", mfc="none", ls="", color=RED, ms=4, label="Best value (within 0.01)"),
               Line2D([], [], marker="o", mfc="none", ls="", color=GROUP_COLOURS[0], ms=4,
                      label="Other values reached by several runs"),
               Line2D([], [], marker="o", mfc="none", ls="", color="0.6", ms=4, label="Single runs"),
               Line2D([], [], ls="--", color=BOUND, label="Bounds")]
    if (~done).any():
        handles.append(Line2D([], [], marker="x", ls="", color="black", ms=4, label="Stopped run"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.05, 1.0), ncol=len(handles), frameon=False,
               fontsize=6.6, handletextpad=0.3, columnspacing=0.6)
    fig.text(0.005, 1 - 0.05 / height, letter, fontsize=9, va="top")
    fig.savefig(OUT / f"figS3_multistart_{model}.pdf")
    fig.savefig(OUT / f"figS3_multistart_{model}.png", dpi=220)
    plt.close(fig)
    return dict(model=model, attempted=len(objectives), failed_penalty=int(ordered.failed.sum()),
                shown_objectives=len(shown), stopped=int((~done).sum()), parameter_vectors=len(par),
                best_start=int(shown.start.iloc[0]), best_objective=float(shown.objective.iloc[0]), colouring_interval=TOL,
                red_runs=int(red.sum()), coloured_groups=int((np.bincount(shown.group)[1:] > 1).sum()),
                max_parameter_deviation_red=float(np.abs(delta).max()),
                x_range=f"{xmin:.3f} to {xmax:.3f}")


conversion = pd.read_csv(ROOT / "../../conversion_reaction_model/fits/results/SCTL_PA_SCSH/starts.csv")
conversion["status"] = "done"
labels = [r"$\log k_1$", r"$\log k_2$", r"$\log s$", r"$\log\tau$", r"$\log D_1$", r"$\log D_2$", r"$\log D_3$"]
# MixedEffectDataIntegration/src/ConversionReaction/fit.jl, theta_lb and theta_ub
lb = np.full(7, np.log(1e-5)); ub = np.r_[np.full(4, np.log(1e3)), np.zeros(3)]
summary = [render("conversion", "(a)", conversion, conversion, labels, lb, ub, 4, 2.4, 0.55)]
objectives = pd.read_csv(ROOT / "data/apoptosis_multistart_objectives.tsv", sep="\t")
parameters = pd.read_csv(ROOT / "data/apoptosis_parameters.csv")
labels = json.loads((ROOT / "data/apoptosis_labels.json").read_text())
# MixedEffectDataIntegration/src/ExtrinsicApoptosis/fit.jl theta_lb, theta_ub in the plotted coordinates,
# entry 22 is logit(alpha/alpha_max) with alpha in [1e-4, alpha_max], so no finite upper bound
alpha_max = 1 - 1e-6
lb = np.r_[np.full(21, np.log(1e-5)), np.log(1e-4 / alpha_max / (1 - 1e-4 / alpha_max)), np.full(2, np.log(1e-5)),
           np.full(11, np.log(1e-4))]
ub = np.r_[np.full(21, np.log(1e5)), np.inf, np.full(2, np.log(1e5)), np.zeros(11)]
summary.append(render("apoptosis", "(b)", objectives, parameters, labels, lb, ub, 24, 3.36, 1.15))
pd.DataFrame(summary).to_csv(RES / "summary.csv", index=False)
print(pd.DataFrame(summary).to_string(index=False))
