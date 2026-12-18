"""Figure 6: profiles of the objective of the conversion model for the seven data combinations (6.5 x 5.6 in).
Reads  results/profiles/profile_<scenario>_p<k>.csv (raw profiles), results/profile_checks/production_points_checks.csv and
       production_checks_summary.json (validity and re-evaluated objective, made by analyse_profile_checks.py), ../../img/icons/.
Writes figures/fig6_conversion_profiles.pdf and .png, results/figure6_plotted_data.csv.
Run from any directory:  python3 plot_profiles.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
def load_icon(path,up=1):
    """Icon as float array; up>1 smooths low-resolution sources (Lanczos) so the embedded image stays smooth at any zoom."""
    im=Image.open(path)
    if up>1:
        if im.mode=="RGBA":bg=Image.new("RGBA",im.size,"white");bg.alpha_composite(im);im=bg.convert("RGB")   # white figure background
        im=im.resize((im.width*up,im.height*up),Image.LANCZOS)
    return np.asarray(im).astype(float)/255

ROOT=Path(__file__).resolve().parent
PG=5e-3          # projected-gradient limit (log coordinates) used by the checks
DST=ROOT/'figures'
CHECKS_DIR=ROOT/'results'/'profile_checks'
CHECKS=pd.read_csv(CHECKS_DIR/'production_points_checks.csv',float_precision='round_trip')
assert json.loads((CHECKS_DIR/'production_checks_summary.json').read_text())['projected_gradient_limit']==PG,'checks made with another projected-gradient limit'
R_LINE=np.exp(-.5)  # Delta J=0.5
SCEN=['SCTL_PA_SCSH','PA_SCSH','SCTL_SCSH','SCTL_PA','SCTL','PA','SCSH']
COL=[1,5,2,6,4,7,3]
# row colours, one shared x axis per column, thick dashed true value, flat R=1 lines where the parameter does
# not enter the objective, data-type icons per row, conversion icon on top
COLORS=['#666666','#0072BD','#D95319','#EDB120','#A2142F','#E080B3','#7E2F8E']
TYPES=[('SCTL','PA','SCSH'),('PA','SCSH'),('SCTL','SCSH'),('SCTL','PA'),('SCTL',),('PA',),('SCSH',)]
XLIM={1:(-4,1),5:(-11.5,.5),2:(-6.5,.5),6:(-12,.5),4:(-3,3),7:(-6.5,.5),3:(.5,1.5)}
XT={1:[-4,-2,0],5:[-10,-5,0],2:[-6,-3,0],6:[-10,-5,0],4:[-2,0,2],7:[-6,-3,0],3:[.6,1,1.4]}
XLAB={1:r'$\log k_1$',2:r'$\log k_2$',3:r'$\log s$',4:r'$\log\tau$',5:r'$\log D_1$',6:r'$\log D_2$',7:r'$\log D_3$'}
TRUTH=np.log([.6,.05,2.5,.9,.1,.1,.1])
ICONS=ROOT.parents[1]/'img'/'icons'
ICON={t:load_icon(ICONS/f'icon_{t.lower()}.png') for t in ('SCTL','PA','SCSH')}
ICON['conversion']=load_icon(ICONS/'icon_conversion.png',4)
plt.rcParams.update({'font.size':7.2,'axes.linewidth':.5,'xtick.major.width':.5,'ytick.major.width':.5,'pdf.fonttype':42,'ps.fonttype':42})
fig,axes=plt.subplots(7,9,figsize=(6.5,5.6),gridspec_kw=dict(width_ratios=[1.68,.38]+[1]*7))
for a in axes[:,1]:a.axis('off')  # spacer for the R ratio arrow
export=[]
for row,scenario in enumerate(SCEN):
    ai=axes[row,0];ai.set(xlim=(-.95,3),ylim=(0,1.1),aspect='equal');ai.axis('off')
    ai.annotate(f'({row+1})',xy=(.05,.55),xytext=(-4,0),textcoords='offset points',ha='right',va='center',fontsize=7.2,annotation_clip=False)   # row number as in Fig. 4
    for j,t in enumerate(('SCTL','PA','SCSH')):
        if t in TYPES[row]:ai.imshow(ICON[t],extent=(j+.05,j+.95,.1,1.0),interpolation='none')
        if row==0:ai.text(j+.35,1.15,t,rotation=40,ha='left',va='bottom',fontsize=7)
    for col,parameter in enumerate(COL):
        ax=axes[row,col+2]
        ax.set_yticks([0,.5,1],labels=['0','0.5','1'] if col==0 else [])
        path=ROOT/'results'/'profiles'/f'profile_{scenario}_p{parameter}.csv'
        if not path.exists():
            ax.text(.5,.5,'Awaiting\nprofile',transform=ax.transAxes,ha='center',va='center',fontsize=6.8,color='.5')
            ax.set_xticks([]);ax.set_ylim(-.03,1.12)
            continue
        d=pd.read_csv(path).sort_values('value')
        finite=np.isfinite(d.objective)&np.isfinite(d.R)
        absent=(d.status=='not_in_objective').all()
        # objective and validity from the checks
        a=CHECKS[(CHECKS.scenario==scenario)&(CHECKS.parameter==parameter)].set_index('point').loc[d.point]
        d=d.assign(objective=a.objective.to_numpy(),R=a.R.to_numpy());finite=np.isfinite(d.objective)&np.isfinite(d.R)
        valid=pd.Series(a.strict_valid.to_numpy(),index=d.index)
        if absent:valid=finite&d.R.eq(1)  # analytic flat profile, R=1 exactly
        y=d.R.where(valid)
        if not absent:ax.axhline(R_LINE,color='.55',lw=.5,ls='--')  # no line in the 9 not_in_objective panels
        ax.plot(d.value,y,color=COLORS[row],lw=1.2,clip_on=True)
        ax.axvline(TRUTH[parameter-1],color='black',lw=1.4,ls=(0,(3,2)))
        ax.set_xlim(*XLIM[parameter]);ax.set_xticks(XT[parameter],labels=[f'{v:g}' for v in XT[parameter]]);ax.set_ylim(-.03,1.12)
        if finite.any() and (d.loc[finite,'R']>1.001).any():
            ax.text(.5,.82,'Below reference',transform=ax.transAxes,ha='center',fontsize=6.2,color='#D55E00')
        ax.tick_params(axis='both',labelsize=7,pad=1,length=2)
        if row<6:ax.set_xticklabels([])
        else:ax.set_xlabel(XLAB[parameter],fontsize=8.5)
        export.append(d.assign(scenario=scenario,parameter=parameter))
fig.subplots_adjust(left=.02,right=.99,top=.885,bottom=.085,wspace=.2,hspace=.22)
x0=axes[0,2].get_position().x0;yb,yt=axes[6,2].get_position().y0,axes[0,2].get_position().y1
fig.add_artist(matplotlib.patches.FancyArrowPatch((x0-.04,yb),(x0-.04,yt+.02),transform=fig.transFigure,arrowstyle='-|>',mutation_scale=8,lw=.8,color='k'))
fig.text(x0-.05,(yb+yt)/2,r'$R$ ratio',rotation=90,ha='right',va='center',fontsize=8.5)
fig.legend(handles=[matplotlib.lines.Line2D([],[],color='k',lw=1.4,ls=(0,(3,2)),label='True value'),
                    matplotlib.lines.Line2D([],[],color='.55',lw=.8,ls='--',label=r'$R=\exp(-0.5)$')],
           loc='lower left',bbox_to_anchor=(x0-.01,yt+.005),frameon=False,fontsize=7.2,handlelength=2.6,ncol=1,labelspacing=.2)
# colour legend, scenario number to row colour
SNAME=['All included','SCTL left out','PA left out','SCSH left out','SCTL only','PA only','SCSH only']
fig.legend(handles=[matplotlib.lines.Line2D([],[],color=COLORS[k],lw=2,label=f'({k+1}) {SNAME[k]}') for k in range(7)],
           loc='lower right',bbox_to_anchor=(.995,yt+.0),frameon=False,fontsize=7.2,handlelength=1.6,ncol=3,columnspacing=1.0,labelspacing=.2)
fig.add_axes([.01,.925,.11,.07]).imshow(ICON['conversion'],interpolation='none');fig.axes[-1].axis('off')
name='fig6_conversion_profiles'
DST.mkdir(exist_ok=True)
fig.savefig(DST/f'{name}.pdf')
fig.savefig(DST/f'{name}.png',dpi=240)
if export:pd.concat(export,ignore_index=True).to_csv(ROOT/'results'/'figure6_plotted_data.csv',index=False)
print(DST/f'{name}.pdf')
