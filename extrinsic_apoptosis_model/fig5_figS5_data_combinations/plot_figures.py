"""Figure 5 (panels a and b/c) and Figure S5 (single-cell fits of the all-data estimate) from saved prediction exports.

Reads (relative to this folder)
  results/<scenario>/{population_draws,population_quantiles,pa,scsh,conditional_points}.csv and results/all/figS5_curves.csv,
    scenario in all, pa_scsh, sctl_scsh, sctl_pa, cd95 (written by export_predictions.jl)
  ../../MixedEffectDataIntegration/data/ExtrinsicApoptosis/{sctl,sctl_events}.csv (single-cell data)
  ../fits/results/<scenario>/starts.csv (per-start objectives, for the variance of the 10 best objective values in panel c)
  ../../img/icons/icon_{sctl,pa,scsh,apoptosis}.png
Writes
  figures/fig5a.{pdf,png}, figures/fig5bc.{pdf,png}, figures/figS5_part1..4.{pdf,png}
  results/relative_errors.csv (the numbers shown in panel b)
Run (from any folder, no model evaluations)
  python3 plot_figures.py              Figure 5 and Figure S5
  python3 plot_figures.py --skip-s5    Figure 5 only
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
def load_icon(path, up=1):
    """Icon as float RGBA/RGB array. up>1 enlarges low-resolution sources (Lanczos) so the embedded image stays smooth at any zoom.
    The cell icon is composited on white and its left, right and bottom edges, where the cell is cut off by the image
    border, fade to white over 30 source pixels and near-white background pixels become pure white, so that no rectangular edge remains."""
    im = Image.open(path)
    if up > 1:
        if im.mode == "RGBA":   # figures have a white background
            bg = Image.new("RGBA", im.size, "white"); bg.alpha_composite(im); im = bg.convert("RGB")
        im = im.resize((im.width * up, im.height * up), Image.LANCZOS)
        a = np.asarray(im).astype(float) / 255
        if Path(path).name == "icon_apoptosis.png":
            h, w = a.shape[:2]; yy, xx = np.mgrid[0:h, 0:w]
            d = np.minimum(np.minimum(xx, w - 1 - xx), h - 1 - yy) / (30.0 * up)
            t = np.clip(d, 0, 1); a = 1 - (1 - a) * (t * t * (3 - 2 * t))[..., None]
            m = a.min(axis=2, keepdims=True); u = np.clip((m - 0.90) / 0.04, 0, 1)   # near-white background tint to pure white
            a = a * (1 - u) + u
        return a
    return np.asarray(im).astype(float) / 255
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import LogLocator, NullLocator, FuncFormatter

HERE = Path(__file__).resolve().parent
SCENARIOS = ["all", "pa_scsh", "sctl_scsh", "sctl_pa", "cd95"]
RES = HERE / "results"
FIG = HERE / "figures"
FITS = HERE.parent / "fits" / "results"
PACKAGE = HERE.parents[1] / "MixedEffectDataIntegration"
# Colours, fixed y axes per column, data-type icons per row/group, apoptosis icon at the panel letters
COLORS = dict(p18="#D55E00", p43="#0072B2", PrERF1="#E69F00", PrNESF2="#AA4499",
              PA="#D95319", SCSH="#EDB120", prediction="#77AC30", data="0.35",
              cd95="#0072BD", wt="#4D99B3")
ROW_LABELS = ["All data", "PA + SCSH", "SCTL + SCSH", "SCTL + PA", "No WT SCTL/PA"]
TYPES = [("SCTL","PA","SCSH"),("PA","SCSH"),("SCTL","SCSH"),("SCTL","PA"),("SCTL","PA","SCSH")]
ICONS = HERE.parents[1] / "img" / "icons"
ICON = {k: load_icon(ICONS / f"icon_{k.lower()}.png", 4 if k == "apoptosis" else 1) for k in ("SCTL","PA","SCSH","apoptosis")}


def icon_row(ax, types, header=False, note="", number=None, lead=0):
    ax.set(xlim=(-lead,3),ylim=(0,1.1),aspect="equal");ax.axis("off")
    if number:ax.annotate(f"({number})",xy=(.05,.55),xytext=(-4,0),textcoords="offset points",ha="right",va="center",fontsize=8,annotation_clip=False)   # row number, right-aligned 4 pt left of the first icon
    for j,t in enumerate(("SCTL","PA","SCSH")):
        if t in types:ax.imshow(ICON[t],extent=(j+.05,j+.95,.1,1.0),interpolation="none")
        if header:ax.text(j+.35,1.15,t,rotation=40,ha="left",va="bottom",fontsize=8)
    if note:ax.text(1.5,.02,note,ha="center",va="top",fontsize=7.5)


def panel_letter(fig, x, y, letter, w=.06, h=.085):
    fig.text(x,y,f"({letter})",fontsize=10,va="top")
    fig.add_axes([x+.035,y-h+.01,w,h]).imshow(ICON["apoptosis"],interpolation="none");fig.axes[-1].axis("off")


def vertical_arrow(fig, x, y0, y1, label):
    fig.add_artist(matplotlib.patches.FancyArrowPatch((x,y0),(x,y1),transform=fig.transFigure,arrowstyle="-|>",
                                                      mutation_scale=7,lw=.7,color="k"))
    fig.text(x-.004,(y0+y1)/2,label,rotation=90,ha="right",va="center",fontsize=7.5)


plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})


def relative_error(model, data):
    return float(np.linalg.norm(np.asarray(model)-np.asarray(data))/np.linalg.norm(data))


def metrics():
    records = []
    for scenario in SCENARIOS:
        folder = RES / scenario
        p = pd.read_csv(folder / "conditional_points.csv") if scenario != "pa_scsh" else None
        for line, code in [("CD95-HeLa", "SCTL CD95"), ("wt-HeLa", "SCTL WT")]:
            identified = scenario != "pa_scsh" and not (scenario == "cd95" and line == "wt-HeLa")
            group = p[p.cell_line.eq(line) & p.observable.isin(["p18", "p43"])] if identified else None
            records.append(dict(scenario=scenario, quantity=code, identified=identified,
                                status="fitted" if identified else "not identified",
                                n=len(group) if identified else 0,
                                relative_error=relative_error(group.model, group.data) if identified else np.nan))
            group = p[p.cell_line.eq(line) & p.observable.eq("death")] if identified else None
            records.append(dict(scenario=scenario, quantity="Event CD95" if line == "CD95-HeLa" else "Event WT",
                                identified=identified, status="fitted" if identified else "not identified",
                                n=len(group) if identified else 0,
                                relative_error=relative_error(group.model, group.data) if identified else np.nan))
        pa = pd.read_csv(folder / "pa.csv")
        # Keep the dimensionless PA time courses separate from t0 concentrations
        # and volumes. A raw norm over those different physical units is invalid.
        pa = pa[pa.data.notna() & pa.identified & pa.experiment.isin([9,10]) & pa.time.gt(0)]
        status = "fitted" if pa.fitted.all() else "predicted" if not pa.fitted.any() else "mixed"
        records.append(dict(scenario=scenario, quantity="PA", identified=True, status=status,
                            n=len(pa), relative_error=relative_error(pa.model, pa.data)))
        sc = pd.read_csv(folder / "scsh.csv")
        records.append(dict(scenario=scenario, quantity="SCSH", identified=True,
                            status="fitted" if sc.fitted.all() else "predicted",
                            n=len(sc), relative_error=relative_error(sc.model, sc.var_log)))
    pd.DataFrame(records).to_csv(RES / "relative_errors.csv", index=False)
    variance = []
    for scenario in SCENARIOS:
        if scenario == "all":
            starts = pd.read_csv(FITS / "all" / "starts.csv")
            values = starts.loc[starts.status.eq("done"), "objective"].nsmallest(10)
        else:
            starts = pd.read_csv(FITS / scenario / "starts.csv")
            values = starts.loc[starts.used, "objective"].nsmallest(10)
        assert len(values) == 10 and np.isfinite(values).all()
        variance.append(dict(scenario=scenario, n=10, sample_variance=float(values.var(ddof=1))))
    return pd.DataFrame(records), pd.DataFrame(variance)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=.04)
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


def fig5a(design, events):
    # axes placed in inches (width 6.3 in = text width), gaps sized for tick labels, arrow and axis label
    gaps_w = [(.90, .46), (.66, .46), (.66, .56), (.48, .66), (.66, .60), (.44, 0)]   # (axes width, gap before next)
    x_cols, x = [.02], .02 + .90 + .46
    for w, gap in gaps_w[1:]:
        x_cols.append(x);x += w + gap
    W = x + .10   # native width, printed at \\textwidth (6.3 in), scale 0.96
    ROW_H, ROW_GAP, TOP = .34, .22, 1.20
    H = TOP + 5 * ROW_H + 4 * ROW_GAP + .38
    fig = plt.figure(figsize=(W, H))
    axes = np.array([[fig.add_axes([x_cols[c] / W, (H - TOP - (r + 1) * ROW_H - r * ROW_GAP) / H,
                                     gaps_w[c][0] / W, ROW_H / H]) for c in range(6)] for r in range(5)])
    headings = ["Time-lapse data\nfor CD95-HeLa", "Time-lapse data\nfor wild type HeLa", "Event data",
                "Population\naverage data", "Snapshot\ndata"]
    for ax, title in zip(axes[0, 1:], headings):
        ax.set_title(title, fontsize=8, fontweight="bold", pad=15)
    YLIM = {1: (-.01, .25), 2: (-.01, .15), 3: (0, 200), 4: (-.06, .2), 5: (-.02, .4)}   # fixed per column; lower margin so error bars/bands at 0 are not clipped, column 1 upper .25 (5-95% band reaches .24)
    YT = {1: [0, .1, .2], 2: [0, .05, .1], 3: [0, 100, 200], 4: [0, .1, .2], 5: [0, .2, .4]}
    for row, scenario in enumerate(SCENARIOS):
        icon_row(axes[row, 0], TYPES[row], header=row == 0, note="without WT" if scenario == "cd95" else "", number=row + 1, lead=1.1)
        folder = RES / scenario
        q = pd.read_csv(folder / "population_quantiles.csv")
        draws = pd.read_csv(folder / "population_draws.csv")
        for col, experiment, line in ((1, 1, "cd95"), (2, 5, "wt")):
            ax = axes[row, col]
            source = q[q.experiment.eq(experiment) & q.observable.eq("p43")]
            observed = design[design.experiment.eq(experiment) & design.measurand.eq("p43")]
            for _, cell in observed.groupby("cell"):
                ax.plot(cell.time, cell.value, ls="--", lw=.35, color="0.35", marker=".", ms=1.6, alpha=.8)
            if not source.identified.all():
                ax.text(.5,.6,"n.i.",ha="center",va="center",transform=ax.transAxes,color="0.35")
            else:
                table = source.pivot(index="time", columns="quantile", values="value")
                for low, high, alpha in [(.05,.95,.12),(.125,.875,.17),(.2,.8,.24)]:
                    ax.fill_between(table.index, table[low], table[high], color=COLORS[line], alpha=alpha, lw=0)
                ax.plot(table.index, table[.5], color=COLORS[line], lw=.9)
            ax.set_xlim(0, 150 if col == 1 else 580)
            ax.set_xticks([0, 100] if col == 1 else [0, 200, 400])
        ax = axes[row, 3]
        observed = events[events.experiment.eq(1)].event_time.to_numpy()
        model = draws[draws.experiment.eq(1)]
        if model.identified.all():
            flier = dict(marker=".", ms=2.5, mec="none")
            bp = ax.boxplot([observed, model.event_time], positions=[0, 1], widths=.45, patch_artist=True,
                            flierprops=flier, medianprops=dict(lw=.8), boxprops=dict(lw=.7),
                            whiskerprops=dict(lw=.7, ls="--"), capprops=dict(lw=.7))
            for k, color in enumerate(["0.35", COLORS["cd95"]]):
                bp["boxes"][k].set(facecolor="white", edgecolor=color)
                bp["medians"][k].set_color(color);bp["fliers"][k].set_markerfacecolor(color)
                for part in ("whiskers", "caps"):
                    for artist in bp[part][2*k:2*k+2]:artist.set_color(color)
        else:
            ax.text(.5,.5,"n.i.",ha="center",va="center",transform=ax.transAxes,color="0.45")
        ax.set_xticks([0, 1], ["Exp", "Sim"] if row == 4 else ["", ""]);ax.set_xlim(-.6, 1.6)
        ax = axes[row, 4]
        pa = pd.read_csv(folder / "pa.csv")
        pa = pa[pa.experiment.eq(9) & pa.observable.eq("p43")]
        observed = pa[pa.data.notna()]
        ax.errorbar(observed.time, observed.data, yerr=observed.sigma, fmt=".", color="0.35", ms=3, lw=.6, capsize=1.8)
        ax.plot(pa.time, pa.model, color=COLORS["PA"] if pa.fitted.all() else COLORS["prediction"], lw=1)
        ax.set_xlim(-5, 85);ax.set_xticks([0, 20, 40, 60, 80])
        ax = axes[row, 5]
        sc = pd.read_csv(folder / "scsh.csv")
        sc = sc[sc.experiment.eq(13) & sc.measurand.eq("CD95R")].iloc[0]
        ax.errorbar([0], [sc.var_log], yerr=[sc.se_var_log], fmt=".", color="0.35", ms=3, lw=.7, capsize=2)
        ax.plot([0], [sc.model], "o", ms=2.5, color=COLORS["SCSH"] if sc.fitted else COLORS["prediction"])
        ax.set_xlim(-1, 1);ax.set_xticks([0])
        for col in range(1, 6):
            ax = axes[row, col]
            ax.set_ylim(*YLIM[col]);ax.set_yticks(YT[col], labels=[f"{v:g}" for v in YT[col]])
            ax.spines[["top", "right"]].set_visible(True)
            ax.tick_params(length=2, pad=1.5)
            if row < 4 and col != 3:ax.set_xticklabels([])
            if row == 4 and col != 3:ax.set_xlabel("Time [min]")
    yb, yt = axes[4, 1].get_position().y0, axes[0, 1].get_position().y1
    for col, label in ((1, "p43 [a.u.]"), (3, "Event time [min]"), (4, "p43 [normalized]"),
                       (5, "Variation at $t_0$ (CD95R)")):
        vertical_arrow(fig, axes[0, col].get_position().x0 - (.27 if col == 1 else .33) / W, yb, yt + .02, label)
    panel_letter(fig, .005, .995, "a")
    patch = lambda a: Rectangle((0,0),1,1,facecolor=COLORS["cd95"],alpha=a,edgecolor=COLORS["cd95"],lw=.5)
    handles = [Line2D([],[],color="0.35",ls="--",marker=".",ms=4,lw=.7,label="Experimental data"),
               Line2D([],[],color="0.35",marker="_",ms=6,lw=0,label="Standard deviation / standard error"),
               Line2D([],[],color=COLORS["cd95"],lw=1.2,label="SCTL, event, CD95 fitting"),
               Line2D([],[],color=COLORS["wt"],lw=1.2,label="SCTL, wt fitting"),
               Line2D([],[],color=COLORS["PA"],lw=1.2,label="PA fitting"),
               Line2D([],[],color=COLORS["SCSH"],marker="o",ms=3,lw=0,label="SCSH fitting"),
               Line2D([],[],color=COLORS["prediction"],lw=1.2,label="Prediction"),
               patch(.12), patch(.12+.17-.12*.17), patch(1-(1-.12)*(1-.17)*(1-.24))]
    labels = [h.get_label() for h in handles[:7]] + ["5th to 95th percentile", "12.5th to 87.5th percentile",
                                                      "20th to 80th percentile"]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.80 / W, .995), ncol=3, fontsize=7.5, frameon=False,
               handlelength=2.2, columnspacing=1.2, labelspacing=.3)
    save(fig, "fig5a")


def fig5bc(errors, variance):
    columns=["SCTL CD95","SCTL WT","Event CD95","Event WT","PA","SCSH"]
    labels=["SCTL CD95","SCTL WT","Events CD95","Events WT","PA curves","SCSH"]
    shades=[COLORS["cd95"],COLORS["wt"],"#004C80","#8DB8D6",COLORS["PA"],COLORS["SCSH"]]
    fig=plt.figure(figsize=(6.3,1.8))
    ax=fig.add_axes([.075,.53,.62,.30]);other=fig.add_axes([.835,.53,.155,.30])   # axes top .83 so panel icons clear tick labels
    width=.13
    for i,scenario in enumerate(SCENARIOS):
        for j,name in enumerate(columns):
            r=errors[errors.scenario.eq(scenario)&errors.quantity.eq(name)].iloc[0]
            x=i+(j-2.5)*width
            if not r.identified:
                ax.text(x,1.25e-3,"n.i.",rotation=90,ha="center",va="bottom",fontsize=7.5,color="0.35")
                continue
            ax.bar(x,r.relative_error,width*.9,color=COLORS["prediction"] if r.status=="predicted" else shades[j])
    ax.set_yscale("log");ax.set_ylim(1e-3,3);ax.set_xlim(-.5,4.5)
    ax.set_xticks(range(5),[""]*5);ax.tick_params(axis="x",length=0)
    ax.set_ylabel("Relative error")
    for i,scenario in enumerate(SCENARIOS):   # data-type icons below each group
        x0,_=fig.transFigure.inverted().transform(ax.transData.transform((i-.45,1)))
        x1,_=fig.transFigure.inverted().transform(ax.transData.transform((i+.45,1)))
        icon_row(fig.add_axes([x0,.21,x1-x0,.23]),TYPES[i],note="without WT" if scenario=="cd95" else "")
        fig.text((x0+x1)/2,.065,f"({i+1})",ha="center",va="center",fontsize=8)
    handles=[Rectangle((0,0),1,1,color=c) for c in shades+[COLORS["prediction"]]]
    ax.legend(handles,labels+["Prediction"],ncol=4,fontsize=7.5,frameon=False,loc="lower right",
              bbox_to_anchor=(1,1.0),handlelength=1,handletextpad=.4,columnspacing=.9)
    vals=variance.set_index("scenario").loc[SCENARIOS,"sample_variance"]
    stem=["#404040",COLORS["cd95"],COLORS["PA"],COLORS["SCSH"],COLORS["wt"]]
    other.set_yscale("log");other.set_ylim(1e-22,1e-4)
    other.vlines(range(5),1e-22,vals,colors=stem,lw=.8)
    other.scatter(range(5),vals,color=stem,s=16,zorder=3)
    other.set_xlim(-.6,4.6)
    other.set_xticks(range(5),["All included","SCTL left out","PA left out","SCSH left out","WT SCTL/PA left out"],
                     rotation=40,ha="right",rotation_mode="anchor",fontsize=7.5)
    other.set_ylabel("Var (10 best\nobjective\nvalues)",fontsize=7.5)
    other.yaxis.set_major_locator(LogLocator(base=10,numticks=5));other.yaxis.set_minor_locator(NullLocator())
    for a in (ax,other):a.spines[["top","right"]].set_visible(True)
    panel_letter(fig,.005,.99,"b",h=.15);panel_letter(fig,.725,.99,"c",h=.15)
    save(fig,"fig5bc")


def s5():
    points=pd.read_csv(RES/"all/conditional_points.csv")
    curves=pd.read_csv(RES/"all/figS5_curves.csv")
    labels={"p18":"p18 [a.u.]","p43":"p43 [a.u.]","PrERF1":"ER probe [a.u.]","PrNESF2":"NES probe [a.u.]"}
    for part,experiments in enumerate(((1,2),(3,4),(5,6),(7,8)),1):
        fig=plt.figure(figsize=(6.7,7.0))
        blocks=fig.add_gridspec(2,1,left=.10,right=.98,top=.91,bottom=.07,hspace=.40)
        for block,experiment in enumerate(experiments):
            grid=blocks[block].subgridspec(2,3,wspace=.55,hspace=.65)
            axes=np.array([[fig.add_subplot(grid[i,j]) for j in range(3)] for i in range(2)])
            cells=points[points.experiment.eq(experiment)]
            condition=curves[curves.experiment.eq(experiment)]
            n=cells.global_cell.nunique();line=cells.cell_line.iloc[0];dose=cells.L.iloc[0]
            title_y=blocks[block].get_position(fig).y1+.028
            fig.text(.1,title_y,f"Dataset {experiment} · {line} · CD95L {dose:g} nM · {n} cells",fontsize=8)
            slots=[axes[0,0],axes[0,1],axes[0,2],axes[1,0]]
            for ax,name in zip(slots,labels):
                for _,group in condition[condition.observable.eq(name)].groupby("global_cell"):
                    ax.plot(group.time,group.model,color="0.2",alpha=.35,lw=.55)
                observed=cells[cells.observable.eq(name)]
                ax.errorbar(observed.time,observed.data,yerr=observed.sigma,fmt=".",ms=1.8,
                            color=COLORS[name],alpha=.65,lw=.35,rasterized=True)
                ax.set_xlabel("Time [min]");ax.set_ylabel(labels[name])
            for col,name,label in [(1,"Volume","Cell volume"),(2,"death","Death time [min]")]:
                ax=axes[1,col];group=cells[cells.observable.eq(name)]
                ax.scatter(group.data,group.model,s=13,facecolor="none",edgecolor="0.25",lw=.7)
                lo=min(group.data.min(),group.model.min());hi=max(group.data.max(),group.model.max())
                ax.plot([lo,hi],[lo,hi],color="0.6",ls="--",lw=.65)
                ax.set_xlabel("Measured "+label.lower());ax.set_ylabel("Fitted "+label.lower())
        save(fig,f"figS5_part{part}")


def main():
    FIG.mkdir(exist_ok=True)
    data=PACKAGE/"data/ExtrinsicApoptosis"
    design=pd.read_csv(data/"sctl.csv");events=pd.read_csv(data/"sctl_events.csv")
    error,variance=metrics()
    with plt.rc_context({"font.size":8,"pdf.fonttype":42,"ps.fonttype":42}):fig5a(design,events);fig5bc(error,variance)   # text close to caption size at text width
    if "--skip-s5" not in sys.argv:s5()
    print("Wrote fig5a, fig5bc"+("" if "--skip-s5" in sys.argv else " and figS5_part1-4"))


if __name__ == "__main__":
    main()
