"""Summarize the 160 x 500 inner solves and render Supplementary Figure S2.

The grouping tolerance is an objective-gap diagnostic, not statistical coverage.
The reference is the best recorded negative log joint density, including both
diagnostic starts. Non-finite solves remain in the denominators and raw outputs.

Run from this folder (or any other):  python3 analyse.py
Reads   results/cell_*.csv   one file per cell with all 502 solves (written by study.jl).
        Full mode: all 160 cell files present. per_cell.csv and summary.json are recomputed.
        Plot-only mode (as shipped): only results/cell_141.csv (the representative cell used in
        panels b-e) is present; per_cell.csv is read from results/.
Writes  figures/figS2_inner_robustness.{pdf,png}; full mode also results/per_cell.csv, results/summary.json.
"""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
TOL = 1e-4
files = sorted(RES.glob("cell_*.csv"))
FULL = len(files) == 160
runs = pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
assert (runs.groupby("cell").kind.count()==502).all()
assert (runs[runs.kind=="random"].groupby("cell").start.nunique()==500).all()
rows=[]
for cell,group in (runs.groupby("cell") if FULL else []):
    finite=np.isfinite(group.log_joint_density)
    assert finite.any(),cell
    best=group.loc[group.log_joint_density.idxmax()]
    draws=group[group.kind=="random"]
    gap=float(best.log_joint_density)-draws.log_joint_density
    stored=group[group.kind=="stored"].iloc[0]
    rows.append(dict(cell=int(cell),experiment=int(best.experiment),random_starts=len(draws),
        finite_random=int(np.isfinite(draws.log_joint_density).sum()),errors=int(draws.error.notna().sum()),
        near_best=int((np.isfinite(gap)&(gap<=TOL)).sum()),
        near_best_1e5=int((np.isfinite(gap)&(gap<=1e-5)).sum()),
        near_best_1e3=int((np.isfinite(gap)&(gap<=1e-3)).sum()),
        best_log_joint_density=float(best.log_joint_density),best_kind=best.kind,best_start=int(best.start),
        improvement_over_stored=float(best.log_joint_density-stored.log_joint_density),
        max_gradient_random=float(draws.gradient_norm.max())))
if FULL:
    assert runs.cell.nunique()==160
    summary=pd.DataFrame(rows)
    summary.to_csv(RES/"per_cell.csv",index=False)
else:
    summary=pd.read_csv(RES/"per_cell.csv")
selected=int(summary.sort_values(["near_best","cell"]).iloc[0].cell)
cellruns=runs[runs.cell==selected]
assert len(cellruns)==502, f"results/cell_{selected:03d}.csv missing"
best=cellruns.loc[cellruns.log_joint_density.idxmax()]
draws=cellruns[cellruns.kind=="random"].copy()
draws["gap"]=float(best.log_joint_density)-draws.log_joint_density
draws=draws.sort_values(["gap","start"])
finite=draws[np.isfinite(draws.gap)].copy()
zcols=[f"z{j}" for j in range(1,9)]
zref=best[zcols].to_numpy(float)
z=finite[zcols].to_numpy(float)
near=finite.gap.to_numpy()<=TOL
info=dict(cells=160,random_starts=80000,diagnostic_starts=320,tolerance=TOL,
    near_best_min=int(summary.near_best.min()),near_best_median=float(summary.near_best.median()),
    near_best_max=int(summary.near_best.max()),all_500_near_best_cells=int((summary.near_best==500).sum()),
    finite_random=int(summary.finite_random.sum()),errors=int(summary.errors.sum()),
    max_improvement_over_stored=float(summary.improvement_over_stored.max()),
    representative_cell=selected,representative_experiment=int(best.experiment),
    n_cells_with_stored_improvement_above_tolerance=int((summary.improvement_over_stored>TOL).sum()))
if FULL: (RES/"summary.json").write_text(json.dumps(info,indent=2)+"\n")
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False})
BLUE,GREY="#0072BD","0.65"
fig=plt.figure(figsize=(7.2,6.3))
gs=fig.add_gridspec(3,2,height_ratios=[0.9,1.1,1.9],left=.15,right=.98,bottom=.09,top=.94,hspace=.65,wspace=.62)
ax=fig.add_subplot(gs[0,:])
counts=summary.near_best.value_counts().sort_index()
ax.bar(counts.index,counts.values,width=1.6,color=BLUE)
ax.set_yscale("log")
ax.set_ylim(.5,max(float(counts.max())*1.5,2))
ax.set_yticks([1,10,100])
ax.set_xlim(float(counts.index.min())-1,float(counts.index.max())+1)
ax.set_xlabel(r"Prior-drawn starts within $10^{-4}$ of best recorded negative log joint density, per cell")
ax.set_ylabel("Number of cells (log scale)")
ax.set_title("(a) All 160 cells, fixed fitted population parameters",loc="left",fontsize=9)
ax=fig.add_subplot(gs[1,0])
gap=finite.gap.to_numpy()
ax.plot(np.arange(1,len(gap)+1),gap,".",color=GREY,ms=2)
ax.plot(np.flatnonzero(near)+1,gap[near],".",color=BLUE,ms=2)
ax.set_yscale("symlog",linthresh=TOL)
positive=max(float(np.max(gap)),TOL)
ax.set_yticks([0]+[10.0**k for k in range(-4,13,3) if 10.0**k<=positive*1.2])
ax.set_xlabel("Rank of final negative log joint density")
ax.set_ylabel("Negative log joint density gap")
ax.set_title(f"(b) Cell {selected}, all 500 starts",loc="left",fontsize=9)
if len(finite)<500: ax.text(.02,.93,f"Non-finite: {500-len(finite)}",transform=ax.transAxes,va="top")
ax=fig.add_subplot(gs[1,1])
top=gap[:10]
ax.plot(np.arange(1,11),top,"o-",color=BLUE,ms=3,lw=.7)
ax.set_xlabel("Rank of final negative log joint density")
ax.set_ylabel("Negative log joint density gap")
ax.set_title("(c) Best ten starts, zoom",loc="left",fontsize=9)
ymax=max(float(np.max(top)),1e-14);ax.set_ylim(-.08*ymax,1.10*ymax)
formatter=ScalarFormatter(useOffset=False);formatter.set_powerlimits((-2,2));ax.yaxis.set_major_formatter(formatter)
labels=[r"$b_{\mathrm{CD95}}$",r"$b_{\mathrm{FADD}}$",r"$b_{\mathrm{p55}}$",r"$b_{\mathrm{BID}}$",
        r"$b_{\mathrm{PrER}}$",r"$b_{\mathrm{PrNES}}$",r"$b_V$",r"$b_\alpha$"]
jitter=np.random.default_rng(20261030).uniform(-.18,.18,z.shape)
y=np.arange(8)[None,:]+jitter
for col,values,subset,title,xlabel in [
    (0,z,np.ones(len(z),dtype=bool),"(d) All finite final effects",r"$b_j/\sqrt{D_{jj}}$"),
    (1,z-zref,near,"(e) Near-best effects, zoom",r"$(b_j^{\mathrm{run}}-b_j^{\mathrm{ref}})/\sqrt{D_{jj}}$")]:
    ax=fig.add_subplot(gs[2,col])
    ax.scatter(values[subset].ravel(),y[subset].ravel(),s=3,color=GREY if col==0 else BLUE,alpha=.3,lw=0,rasterized=True)
    if col==0:ax.scatter(values[near].ravel(),y[near].ravel(),s=3,color=BLUE,alpha=.4,lw=0,rasterized=True)
    ax.set_yticks(np.arange(8));ax.set_yticklabels(labels);ax.set_ylim(7.5,-.5)
    ax.axvline(0,color="black",ls=":",lw=.7)
    ax.set_xlabel(xlabel);ax.set_title(title,loc="left",fontsize=9)
    limit=max(float(np.max(np.abs(values[subset]))),1e-6);ax.set_xlim(-1.06*limit,1.06*limit)
fig.savefig(FIG/"figS2_inner_robustness.pdf")
fig.savefig(FIG/"figS2_inner_robustness.png",dpi=220)
print(json.dumps(info,indent=2))
