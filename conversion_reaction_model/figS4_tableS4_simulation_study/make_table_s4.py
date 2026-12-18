"""Table S4 (recovery of the conversion-model parameters in the simulation study) as LaTeX rows and a long csv.
Reads results/summary_parameters.csv (bias, RMSE, coverage, fraction at a bound) and results/summary_ci_width.csv
(median width of the 95 % Wald interval) of collect.jl and plot_ci_width_noise.py.
Writes results/table_s4.tex (five blocks Bias, RMSE, median width, coverage, fraction at a bound; rows noise factor
gamma x data combination (1) to (7); n.o. = parameter does not enter the objective) and results/table_s4.csv.
  python3 make_table_s4.py          (from any directory)"""
from pathlib import Path
import numpy as np
import pandas as pd

res = Path(__file__).resolve().parent / "results"
SCEN = ["SCTL_PA_SCSH", "PA_SCSH", "SCTL_SCSH", "SCTL_PA", "SCTL", "PA", "SCSH"]     # data combinations (1) to (7)
PAR = ["log_k1", "log_k2", "log_s", "log_tau", "log_D1", "log_D2", "log_D3"]
HEAD = [r"\log k_1", r"\log k_2", r"\log s", r"\log \tau", r"\log D_1", r"\log D_2", r"\log D_3"]
p = pd.read_csv(res / "summary_parameters.csv").merge(pd.read_csv(res / "summary_ci_width.csv")[
    ["noise_factor", "scenario", "parameter", "median_width"]], on=["noise_factor", "scenario", "parameter"])
p["not_in_objective"] = ~p.scenario.str.contains("SCTL") & p.parameter.isin(["log_s", "log_tau", "log_D3"])
sig3 = lambda x: np.format_float_positional(float(f"{x:.3g}"), trim="-")
BLOCKS = [("Bias", "bias", lambda x: f"{x:.3f}"), ("RMSE", "rmse", lambda x: f"{x:.3f}"),
          (r"Median width of the 95\,\% confidence interval", "median_width", sig3),
          ("Coverage", "coverage", lambda x: f"{x:.2f}"), ("Fraction at a bound", "at_bound", lambda x: f"{x:.2f}")]
lines, long = [], []
for title, column, fmt in BLOCKS:
    lines += [r"\hline", rf"\multicolumn{{9}}{{l}}{{\textbf{{{title}}}}} \tabularnewline", r"\hline"]
    for f in sorted(p.noise_factor.unique()):
        for k, sc in enumerate(SCEN):
            cells = []
            for par in PAR:
                r = p[(p.noise_factor == f) & (p.scenario == sc) & (p.parameter == par)].iloc[0]
                cells.append("n.o." if r.not_in_objective else fmt(r[column]))
                long.append(dict(block=title, noise_factor=f, combination=k + 1, scenario=sc, parameter=par, value=cells[-1]))
            lines.append(f"{int(f) if k == 0 else ''} & ({k+1}) & " + " & ".join(cells) + r" \tabularnewline")
        lines.append(r"\hline")
header = r"$\gamma$ & Data combination & " + " & ".join(f"${h}$" for h in HEAD) + r" \tabularnewline"
(res / "table_s4.tex").write_text(header + "\n" + "\n".join(lines) + "\n")
pd.DataFrame(long).to_csv(res / "table_s4.csv", index=False)
