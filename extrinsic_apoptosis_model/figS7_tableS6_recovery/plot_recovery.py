"""Figure S7 and Table S6 rows (parameter recovery in 100 synthetic datasets).

Reads   results/{coverage_long.csv, coverage_by_parameter.csv} (from coverage.py) and
        data/true_parameters.txt (true parameter vector).
Writes  figures/figS7_apoptosis_recovery.{pdf,png}, results/figS7_tableS6_summary.csv, results/tableS6_rows.tex.
It performs no model fits, excludes no datasets and never selects the diagnostic truth-start fit.
Run from this folder (or any other): python3 plot_recovery.py   (runtime: seconds)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIG = ROOT / "figures"

# Model order and manuscript notation. The last 11 coordinates are log variances.
PARAMETERS = [
    ("log_KDR", r"\log K_{\mathrm{DR}}"),
    ("log_KDL", r"\log K_{\mathrm{DL}}"),
    ("log_kF", r"\log k_{\mathrm{on,FADD}}"),
    ("log_koF", r"\log k_{\mathrm{off,FADD}}"),
    ("log_k55", r"\log k_{\mathrm{on,p55}}"),
    ("log_kcis", r"\log k_{\mathrm{cl,D216,cis}}"),
    ("log_ktr55", r"\log k_{\mathrm{cl,D374,trans,p55}}"),
    ("log_ktr43", r"\log k_{\mathrm{cl,D374,trans,p43}}"),
    ("log_kin", r"\log k_{\mathrm{p18,inactive}}"),
    ("log_kbid", r"\log k_{\mathrm{cl,BID}}"),
    ("log_kpr", r"\log k_{\mathrm{cl,probe}}"),
    ("log_R0_CD95", r"\log \mathrm{CD95}_{\mathrm{tot,over}}"),
    ("log_R0_wt", r"\log \mathrm{CD95}_{\mathrm{tot,wt}}"),
    ("log_FADD0", r"\log \mathrm{FADD}_0"),
    ("log_p55_0", r"\log \mathrm{p55}_0"),
    ("log_BID0", r"\log \mathrm{BID}_0"),
    ("log_PrER0_CD95", r"\log \mathrm{Pr}_{\mathrm{ER},0}^{\mathrm{over}}"),
    ("log_PrER0_wt", r"\log \mathrm{Pr}_{\mathrm{ER},0}^{\mathrm{wt}}"),
    ("log_PrNES0_CD95", r"\log \mathrm{Pr}_{\mathrm{NES},0}^{\mathrm{over}}"),
    ("log_PrNES0_wt", r"\log \mathrm{Pr}_{\mathrm{NES},0}^{\mathrm{wt}}"),
    ("log_V", r"\log V_{\mathrm{c0}}"),
    ("logit_alpha", r"\operatorname{logit}(\alpha/\alpha_{\max})"),
    ("log_sG", r"\log s_{\mathrm{G}}"),
    ("log_sC", r"\log s_{\mathrm{C}}"),
] + [(f"log_D{i}", rf"\log D_{{{i}}}") for i in range(1, 12)]

RECEPTOR = {"log_KDR", "log_kF", "log_R0_CD95", "log_R0_wt"}
BLUE, ORANGE, RED = "#2166AC", "#BF7300", "#B2182B"


def main():
    FIG.mkdir(exist_ok=True)
    long = pd.read_csv(RESULTS / "coverage_long.csv")
    summary = pd.read_csv(RESULTS / "coverage_by_parameter.csv").set_index("parameter")
    names = [name for name, _ in PARAMETERS]
    assert len(long) == 3500
    assert long.dataset.nunique() == 100
    assert set(long.parameter) == set(names)
    assert long.best.isin([f"start{i}" for i in range(2, 11)]).all()
    assert np.isfinite(long[["truth", "parameter_estimate", "standard_error", "lower", "upper"]]).all().all()
    truth_vector = np.loadtxt(ROOT / "data" / "true_parameters.txt")
    rows = []
    for index, (name, label) in enumerate(PARAMETERS):
        data = long.loc[long.parameter.eq(name)]
        assert len(data) == 100 and data.dataset.nunique() == 100
        assert np.allclose(data.truth, truth_vector[index], rtol=0, atol=1e-12)
        assert np.allclose(data.parameter_estimate - 1.96 * data.standard_error, data.lower)
        assert np.allclose(data.parameter_estimate + 1.96 * data.standard_error, data.upper)
        error = (data.parameter_estimate - data.truth).to_numpy()
        covered = (data.lower.le(data.truth) & data.upper.ge(data.truth)).mean()
        width = data.upper - data.lower
        q05, q25, q50, q75, q95 = np.quantile(error, [.05, .25, .5, .75, .95])
        row = dict(parameter=name, label=label, truth=truth_vector[index],
                   bias=error.mean(), root_mean_squared_error=np.sqrt(np.mean(error**2)),
                   median_width=width.median(), coverage=covered,
                   minimum=error.min(), q05=q05, q25=q25, median=q50,
                   q75=q75, q95=q95, maximum=error.max())
        for derived, source in [("bias", "mean_error"), ("root_mean_squared_error", "root_mean_squared_error"),
                                ("median_width", "median_width"),
                                ("coverage", "coverage_all")]:
            assert np.isclose(row[derived], summary.loc[name, source], rtol=1e-12, atol=1e-12)
        rows.append(row)
    stats = pd.DataFrame(rows)
    stats.to_csv(RESULTS / "figS7_tableS6_summary.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "mathtext.fontset": "dejavusans", "axes.linewidth": .6,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "xtick.major.width": .6, "xtick.major.size": 3})
    fig = plt.figure(figsize=(6.5, 6.6))   # wider axes, tight symmetric bbox on save
    ax = fig.add_axes([.17, .16, .52, .755])
    cov = fig.add_axes([.80, .16, .165, .755], sharey=ax)
    y = np.arange(len(stats))
    for panel in (ax, cov):
        panel.axhspan(23.5, 34.5, color="#F3F5F7", zorder=0)
        panel.axhline(23.5, color="#A5A5A5", linewidth=.65, zorder=1)
        panel.set_ylim(34.65, -.65)
        panel.spines[["top", "right", "left"]].set_visible(False)
        panel.tick_params(axis="y", length=0)
        panel.grid(axis="x", color="#E5E5E5", linewidth=.45, zorder=0)
    ax.axvline(0, color="#555555", linewidth=.8, linestyle="--", zorder=1)
    cov.axvline(95, color="#555555", linewidth=.8, linestyle="--", zorder=1)

    rng = np.random.default_rng(20261029)  # Visual jitter only, independent of the study.
    colors = []
    for i, row in stats.iterrows():
        color = RED if row.parameter == "log_koF" else ORANGE if row.parameter in RECEPTOR else BLUE
        colors.append(color)
        error = long.loc[long.parameter.eq(row.parameter), "parameter_estimate"].to_numpy() - row.truth
        tails = error[(error < row.q05) | (error > row.q95)]
        ax.scatter(tails, i + rng.uniform(-.12, .12, len(tails)), s=4,
                   color=color, alpha=.55, linewidths=0, zorder=2)
        ax.plot([row.q05, row.q95], [i, i], color=color, linewidth=.8, zorder=3)
        ax.vlines([row.q05, row.q95], i - .16, i + .16, color=color, linewidth=.8, zorder=3)
        ax.add_patch(Rectangle((row.q25, i - .23), row.q75 - row.q25, .46,
                               facecolor=color, edgecolor="none", alpha=.8, zorder=4))
        ax.plot(row["median"], i, "o", markersize=2.8, markerfacecolor="white",
                markeredgecolor=color, markeredgewidth=.7, zorder=5)
        cov.plot(100 * row.coverage, i, "o", markersize=4.3,
                 markerfacecolor=color, markeredgecolor="white", markeredgewidth=.5)
        cov.text(100.5, i, f"{100 * row.coverage:.0f}", va="center", ha="left", fontsize=7.3, color=color)

    ax.set_yticks(y, [f"${label}$" for _, label in PARAMETERS], fontsize=7.6)
    for tick, color in zip(ax.get_yticklabels(), colors):
        tick.set_color(color)
    ax.set_xscale("symlog", linthresh=.1, linscale=.6, base=10)
    ax.set_xlim(-24, 24)
    ax.set_xticks([-10, -1, -.1, 0, .1, 1, 10], ["−10", "−1", "−0.1", "0", "0.1", "1", "10"])
    ax.tick_params(axis="x", labelsize=7.5)
    ax.minorticks_off()
    ax.set_xlabel("Estimation error\n(symmetric log axis)", fontsize=8.2, labelpad=5)
    cov.set_xlim(70, 100)
    cov.set_xticks([70, 80, 90, 100])
    cov.tick_params(axis="x", labelsize=7.5)
    cov.tick_params(axis="y", labelleft=False)
    cov.set_xlabel("Coverage (%)", fontsize=8.2, labelpad=5)
    fig.text(.17, .947, "a", fontsize=11, fontweight="bold")
    fig.text(.205, .947, "Parameter recovery", fontsize=9)
    fig.text(.80, .947, "b", fontsize=11, fontweight="bold")
    fig.text(.838, .947, "95% intervals", fontsize=9)
    legend = [Line2D([], [], marker="o", linestyle="none", color=c, markersize=4,
                     label=label) for c, label in [(BLUE, "Other parameters"),
                        (ORANGE, "Receptor block"), (RED, "FADD dissociation")]]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.43, .018),
               frameon=False, ncol=3, fontsize=7.5, handletextpad=.3, columnspacing=1.3)
    fig.savefig(FIG / "figS7_apoptosis_recovery.pdf", bbox_inches="tight", pad_inches=.04)
    fig.savefig(FIG / "figS7_apoptosis_recovery.png", dpi=300, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)

    table = []
    for i, row in stats.iterrows():
        if i == 0:
            table.extend([r"\multicolumn{6}{l}{\textbf{Fixed effects}} \tabularnewline", r"\hline"])
        elif i == 24:
            table.extend([r"\hline", r"\multicolumn{6}{l}{\textbf{Random-effect variances}} \tabularnewline", r"\hline"])
        values = [f"${row.label}$", f"{row.truth:.2f}", f"{row.bias:.3f}",
                  f"{row.root_mean_squared_error:.3f}", f"{row.median_width:.3f}", f"{100 * row.coverage:.0f}"]
        table.append(" & ".join(values) + r" \tabularnewline")
    (RESULTS / "tableS6_rows.tex").write_text("\n".join(table) + "\n")

    print(f"Validated all 3500 intervals and 100 selected starts. Figure S7 and Table S6 rows written")
    print(f"Coverage 90–98% for {int(stats.coverage.between(.90, .98).sum())}/35 parameters. "
          f"root mean squared error < 0.5 for {int(stats.root_mean_squared_error.lt(.5).sum())}/35.")


if __name__ == "__main__":
    main()
