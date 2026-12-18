"""Figure S4 of the conversion simulation study: median width of the 95 % Wald intervals (log scale)
against the noise factor gamma, one panel per parameter, one line per data combination. Also writes the table of the
interval measures per noise factor, data combination and parameter (median width, coverage, share not identifiable).
Reads results/estimates.csv (collect.jl), checks the coverage against results/summary_parameters.csv.
Writes results/summary_ci_width.csv, figures/figS4_ci_width_noise.pdf and .png.
  python3 plot_ci_width_noise.py          (from any directory)
Not identifiable: the estimate is at a bound or its interval is not finite (parameter outside the objective).
Width and coverage are over the remaining datasets, as the coverage of collect.jl."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCEN = ["SCTL_PA_SCSH", "PA_SCSH", "SCTL_SCSH", "SCTL_PA", "SCTL", "PA", "SCSH"]
NAME = ["(1) All included", "(2) SCTL left out", "(3) PA left out", "(4) SCSH left out", "(5) SCTL only",
        "(6) PA only", "(7) SCSH only"]
CSCEN = ["#3B3B3B", "#7E2F8E", "#CC79A7", "#8C564B", "#A2142F", "#3D8C8C", "#999933"]   # scenario colours of Figure 4c
PAR = ["log_k1", "log_k2", "log_s", "log_tau", "log_D1", "log_D2", "log_D3"]
TITLE = [r"$\log k_1$", r"$\log k_2$", r"$\log s$", r"$\log \tau$", r"$\log D_1$", r"$\log D_2$", r"$\log D_3$"]

HERE = Path(__file__).resolve().parent
res, figs = HERE / "results", HERE / "figures"
figs.mkdir(exist_ok=True)
e = pd.read_csv(res / "estimates.csv")
e["at_bound"] = e["at_bound"].astype(str).str.lower() == "true"
ok = ~e.at_bound & np.isfinite(e.standard_error)
e["width"] = np.where(ok, e.upper - e.lower, np.nan)
e["covers"] = np.where(ok, (e.lower <= e.true_value) & (e.true_value <= e.upper), np.nan)
s = (e.assign(not_ident=~ok)
      .groupby(["noise_factor", "scenario", "parameter"])
      .agg(datasets=("dataset", "size"), median_width=("width", "median"), coverage=("covers", "mean"),
           not_identifiable=("not_ident", "mean"))
      .reset_index())

# check: coverage equals the one of collect.jl
ref = pd.read_csv(res / "summary_parameters.csv").merge(s, on=["noise_factor", "scenario", "parameter"])
both = ref.coverage_x.notna() & ref.coverage_y.notna()
assert (ref.coverage_x.isna() == ref.coverage_y.isna()).all()
assert np.allclose(ref.coverage_x[both], ref.coverage_y[both], atol=1e-12)
s.to_csv(res / "summary_ci_width.csv", index=False)

fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.8), sharex=True)
for ax, p, title in zip(axes.flat, PAR, TITLE):
    for sc, name, c in zip(SCEN, NAME, CSCEN):
        d = s[(s.parameter == p) & (s.scenario == sc)].sort_values("noise_factor")
        if d.median_width.notna().any():
            ax.plot(d.noise_factor, d.median_width, marker="o", ms=2.5, lw=0.8, color=c, label=name)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([1, 2, 4])
    ax.set_yscale("log")
    ax.tick_params(which="both", labelsize=7)
axes.flat[-1].axis("off")
axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), fontsize=6, loc="center", frameon=False)
for ax in axes[1, :3]:
    ax.set_xlabel(r"Noise factor $\gamma$", fontsize=7)
for ax in axes[:, 0]:
    ax.set_ylabel("Median width of the\n95 % interval (log scale)", fontsize=7)
fig.tight_layout()
fig.savefig(figs / "figS4_ci_width_noise.pdf")
fig.savefig(figs / "figS4_ci_width_noise.png", dpi=200)
