"""Figure S6 and Table S5 (fit quality of the weighted and the unweighted apoptosis fit).

Reads stored population-average (PA) curves, single-cell time-lapse (SCTL) residuals and Gaussian likelihood
decompositions of the weighted fit (start 334 of the 600 start points) and the unweighted fit (start 41) from data/,
results/table_apoptosis.csv (analyse_apoptosis.py) and the SCTL design
../../MixedEffectDataIntegration/data/ExtrinsicApoptosis/sctl.csv. Runs no model evaluations or fits.
Writes figures/figS6_weighting_comparison.{pdf,png}, results/{fit_quality.csv, sctl_by_experiment.csv,
table_s5_rms.csv, table_s5_rows.tex}.
Run from this folder (or any other): python3 plot_weighting.py   (runtime: seconds)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PKG_DATA = ROOT.parent.parent / "MixedEffectDataIntegration" / "data" / "ExtrinsicApoptosis"
OUT = ROOT / "results"
FIG = ROOT / "figures"
FITS = {"weighted": "weighted_start334", "unweighted": "unweighted_start41"}
COLORS = {"weighted": "#0072B2", "unweighted": "#D55E00"}
MEAS = ["p43", "p18+p18i", "p55+DISCp55", "BID", "tBID", "p30"]
LABELS = [r"p43", r"p18 + p18$_{\rm i}$", r"p55 + DISCp55", "BID", "tBID", "p30"]
SCTL = {
    "p18": ("log_likelihood_p18", .001), "p43": ("log_likelihood_p43", .005),
    "PrERF1": ("log_likelihood_PrERF1", 3.), "PrNESF2": ("log_likelihood_PrNESF2", 5.),
    "Volume": ("log_likelihood_volume", 300.),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    def read(path):
        return pd.read_csv(Path(path))

    design = read(PKG_DATA / "sctl.csv")
    counts = design.groupby("measurand").size()
    assert counts.sum() == 5236
    rows, by_experiment, pa = [], [], {}

    def record(fit, quantity, n, chi2):
        rows.append(dict(fit=fit, quantity=quantity, n=int(n), chi2=float(chi2),
                         chi2_per_point=float(chi2 / n), normalized_residual_rms=float(np.sqrt(chi2 / n))))

    for fit, tag in FITS.items():
        pa[fit] = read(DATA / f"pa_{tag}.csv")
        measured = pa[fit].dropna(subset=["data"]).copy()
        measured["chi2"] = ((measured.model - measured.data) / measured.sigma)**2
        tc = measured[measured.dataset.str.startswith("tc") & measured.time.gt(0)]
        assert len(tc) == 48
        record(fit, "PA time courses", len(tc), tc.chi2.sum())
        for name, group in tc.groupby("measurand"):
            assert len(group) == 8
            record(fit, f"PA {name}", len(group), group.chi2.sum())
        t0 = measured[measured.dataset.str.startswith("t0")]
        record(fit, "PA initial means", len(t0), t0.chi2.sum())
        sc = read(DATA / f"scsh_{tag}.csv")
        record(fit, "SCSH variances", len(sc), (((sc.model - sc.data) / sc.standard_error)**2).sum())

        cells = read(DATA / f"cells_{tag}.csv")
        # For a normal observation with known SD, -2(LL + n log(SD sqrt(2pi)))
        # equals the residual sum of squares in units of that SD.
        ss = {name: -2 * (cells[col].sum() + counts[name] * np.log(sd * np.sqrt(2*np.pi)))
              for name, (col, sd) in SCTL.items()}
        assert all(value >= 0 for value in ss.values())
        for name in SCTL:
            record(fit, f"SCTL {name}", counts[name], ss[name])
        record(fit, "SCTL all measurements", counts.sum(), sum(ss.values()))

        point = read(DATA / f"interval_check_{tag}.csv").dropna(
            subset=["observation", "point_prediction", "sigma"])
        assert len(point) == counts["p18"] + counts["p43"] == 2537
        point["chi2"] = ((point.point_prediction - point.observation) / point.sigma)**2
        for name in ("p18", "p43"):
            direct = point[point.observable.eq(name)].chi2.sum()
            assert np.isclose(direct, ss[name], rtol=1e-6)
        record(fit, "SCTL p18+p43", len(point), point.chi2.sum())
        for line, group in point.groupby("cell_line"):
            record(fit, f"SCTL p18+p43 {line}", len(group), group.chi2.sum())
        for experiment, group in point.groupby("experiment"):
            by_experiment.append(dict(fit=fit, experiment=int(experiment),
                                      cell_line=group.cell_line.iloc[0], n=len(group),
                                      normalized_residual_rms=float(np.sqrt(group.chi2.mean()))))
        events = read(DATA / f"sctl_{tag}.csv")
        death = events[events.kind.eq("death")]
        record(fit, "SCTL death times", len(death), (((death.model-death.data)/5.)**2).sum())
        volume = events[events.kind.eq("volume")]
        assert np.isclose((((volume.model-volume.data)/300.)**2).sum(), ss["Volume"], rtol=1e-6)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "fit_quality.csv", index=False)
    pd.DataFrame(by_experiment).to_csv(OUT / "sctl_by_experiment.csv", index=False)
    wide = metrics.pivot(index="quantity", columns="fit", values="normalized_residual_rms")

    # Cross-check against the per-data-type table of analyse_apoptosis.py.
    saved = read(OUT / "table_apoptosis.csv")
    for fit in ("weighted", "unweighted"):
        for quantity, table_name in [("PA time courses", "PA time courses"),
                                   ("SCSH variances", "SCSH"),
                                   ("SCTL death times", "SCTL death times"),
                                   ("SCTL Volume", "SCTL volumes")]:
            expected = saved.loc[saved.fit.eq(fit) & saved.data.eq(table_name), "chi2_per_point"].iloc[0]
            assert np.isclose(wide.loc[quantity, fit]**2, expected, rtol=1e-7)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .6, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(6.53, 6.8))
    grid = fig.add_gridspec(4, 3, left=.085, right=.975, bottom=.37, top=.90,
                           hspace=.80, wspace=.43)
    for dose_index, (dataset, dose) in enumerate([("tc1", "50"), ("tc2", "500")]):
        for j, (measurand, label) in enumerate(zip(MEAS, LABELS)):
            row, col = 2*dose_index + j//3, j%3
            ax = fig.add_subplot(grid[row, col])
            for fit, color in COLORS.items():
                data = pa[fit]
                data = data[data.dataset.eq(dataset) & data.measurand.eq(measurand)].sort_values("time")
                ax.plot(data.time, data.model, color=color, lw=1.1,
                        ls="-" if fit == "weighted" else "--")
            data = pa["weighted"]
            data = data[data.dataset.eq(dataset) & data.measurand.eq(measurand)].dropna(subset=["data"])
            ax.errorbar(data.time, data.data, yerr=data.sigma, fmt="o", color=".2",
                        ms=2.3, capsize=1.8, lw=.65, zorder=4)
            ax.set_title(f"{label}, {dose} ng/ml", fontsize=7.6, pad=3)
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.yaxis.set_major_locator(MaxNLocator(3))
            if j < 3:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Time (min)", fontsize=7.6, labelpad=1)
            ax.tick_params(length=2, pad=1.5)
    fig.text(.012, .925, "a", fontsize=11, fontweight="bold")
    fig.text(.055, .925, "Population-average time courses", fontsize=9)
    fig.text(.014, .635, "Protein fraction", fontsize=8, rotation=90, va="center")

    def rms_panel(bounds, quantities, labels):
        ax = fig.add_axes(bounds)
        for i, quantity in enumerate(quantities):
            a, b = wide.loc[quantity, ["weighted", "unweighted"]]
            ax.plot([a, b], [i, i], color=".72", lw=1, zorder=1)
            for fit, value in [("weighted", a), ("unweighted", b)]:
                ax.plot(value, i, "o" if fit == "weighted" else "s", color=COLORS[fit],
                        ms=4, markeredgewidth=.4, markeredgecolor="white", zorder=3)
        ax.set_yticks(range(len(labels)), labels, fontsize=7.5)
        ax.set_ylim(len(labels)-.5, -.5)
        ax.set_xlim(0, 2.5)
        ax.set_xticks([0, 1, 2])
        ax.axvline(1, color=".65", lw=.65, ls=":", zorder=0)
        ax.set_xlabel("Normalized residual RMS", fontsize=7.8, labelpad=2)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.tick_params(axis="x", length=2, pad=2)
        ax.spines["left"].set_visible(False)
        return ax

    rms_panel([.19, .085, .285, .18], [f"PA {name}" for name in MEAS], LABELS)
    rms_panel([.705, .085, .27, .18],
              ["SCTL p18", "SCTL p43", "SCTL PrERF1", "SCTL PrNESF2", "SCTL Volume", "SCTL death times"],
              ["p18", "p43", "ER probe", "NES probe", "Volume", "Death time"])
    fig.text(.012, .29, "b", fontsize=11, fontweight="bold")
    fig.text(.055, .29, "PA fit quality", fontsize=9)
    fig.text(.535, .29, "c", fontsize=11, fontweight="bold")
    fig.text(.578, .29, "SCTL fit quality", fontsize=9)
    legend = [Line2D([], [], color=COLORS["weighted"], lw=1.2, marker="o", ms=3.5, label="Weighted"),
              Line2D([], [], color=COLORS["unweighted"], lw=1.2, ls="--", marker="s", ms=3.5, label="Unweighted"),
              Line2D([], [], color=".2", marker="o", linestyle="none", ms=3, label="Data ± 1 SD")]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.52, .993),
               ncol=3, frameon=False, fontsize=8, columnspacing=1.7)
    fig.savefig(FIG / "figS6_weighting_comparison.pdf")
    fig.savefig(FIG / "figS6_weighting_comparison.png", dpi=300)
    plt.close(fig)

    selected = ["PA time courses", "PA p43", "PA p18+p18i", "PA p55+DISCp55", "PA initial means",
                "SCSH variances", "SCTL all measurements", "SCTL p18+p43", "SCTL p18", "SCTL p43",
                "SCTL p18+p43 CD95-HeLa", "SCTL p18+p43 wt-HeLa", "SCTL death times", "SCTL Volume"]
    metrics[metrics.quantity.isin(selected)].to_csv(OUT / "table_s5_rms.csv", index=False)
    groups = [
        ("Population-average data", [
            ("PA time courses", "Time courses"), ("PA p43", r"\quad p43"),
            ("PA p18+p18i", r"\quad p18 + p18$_{\rm i}$"),
            ("PA p55+DISCp55", r"\quad p55 + DISCp55"), ("PA initial means", "Initial means")]),
        ("Single-cell snapshot data", [("SCSH variances", "Variances")]),
        ("Single-cell time-lapse data", [
            ("SCTL all measurements", "All measurements"), ("SCTL p18+p43", r"\quad p18 and p43"),
            ("SCTL p18", r"\quad p18"), ("SCTL p43", r"\quad p43"),
            ("SCTL p18+p43 CD95-HeLa", "p18 and p43, CD95-HeLa"),
            ("SCTL p18+p43 wt-HeLa", "p18 and p43, wild-type HeLa"),
            ("SCTL death times", "Death times"), ("SCTL Volume", r"\quad Volume")]),
    ]
    table_rows = []
    for title, members in groups:
        table_rows += [r"\hline", rf"\multicolumn{{4}}{{l}}{{\textbf{{{title}}}}} \tabularnewline"]
        for quantity, label in members:
            n = metrics.loc[metrics.quantity.eq(quantity) & metrics.fit.eq("weighted"), "n"].iloc[0]
            weighted, unweighted = wide.loc[quantity, ["weighted", "unweighted"]]
            table_rows.append(f"{label} & {n} & {weighted:.3f} & {unweighted:.3f}" + r" \tabularnewline")
    table_rows += [r"\hline", r"\multicolumn{4}{l}{\textbf{Log-likelihood}} \tabularnewline"]
    for quantity, label in [("SCTL (all, unweighted FOCEI)", "SCTL, sum over cells"),
                            ("PA (all)", "PA"), ("SCSH", "SCSH")]:
        values = saved[saved.data.eq(quantity)].set_index("fit").log_likelihood
        table_rows.append(f"{label} & & {values['weighted']:.3f} & {values['unweighted']:.3f}" + r" \tabularnewline")
    (OUT / "table_s5_rows.tex").write_text("\n".join(table_rows)+"\n")
    print(wide.loc[selected].round(6).to_string())
    print(f"Validated saved residual sums and wrote Figure S6 to {FIG}")


if __name__ == "__main__":
    main()
