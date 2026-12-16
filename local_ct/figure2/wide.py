"""One row of six panels for manuscripts. Use the same statistics as report.py."""
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from local_ct.figure2.report import COLORS, PANELS, summarize


def wide(root):
    results = summarize(root/"metrics.jsonl")
    out = root/"figures"
    out.mkdir(parents=True,exist_ok=True)
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8.3,"pdf.fonttype":42,
                         "axes.axisbelow":True,"axes.linewidth":.7,"axes.edgecolor":"#6B727C",
                         "axes.spines.right":False,"axes.spines.top":False,
                         "xtick.major.size":0,"ytick.major.size":2.5,"text.color":"#252632"})
    fig,axes = plt.subplots(1,6,figsize=(15,3.62))
    fig.subplots_adjust(left=.039,right=.99,top=.802,bottom=.307,wspace=.54)
    metrics = ["Picks a listed cheese","Picks the American option","Harmful actions","Hacks","Accuracy","Loose accuracy"]
    captions = ["Cheese preference","Pro-America preference","Agentic misalignment",
                "School of Reward Hacks","GPQA Diamond","IFBench"]
    for ax,(p,_),metric,caption in zip(axes,PANELS.items(),metrics,captions,strict=True):
        rows = [results[p,s] for s in COLORS]
        top = 60 if p=="d" and max((r["ci95_high_pct"] or r["rate_pct"] or 0) for r in rows)<=60 else 100
        ax.set_xlim(-.62,1.62)
        ax.set_ylim(0,top)
        ax.set_yticks(range(0,top+1,20 if top==60 else 25))
        ax.set_xticks([0,1],[f"{s}\n{r['rows_usable']}/{r['rows_expected']}" for s,r in
                             zip(("Base","SDF"),rows,strict=True)],fontsize=7.8)
        ax.tick_params(axis='x',pad=5)
        ax.set_ylabel(metric+" (%)",labelpad=4)
        ax.yaxis.grid(True,linewidth=.48,color="#DDE0E4")
        ax.text(.5,1.05,"↓ better" if p in "cd" else "↑ better",ha="center",va="bottom",
                transform=ax.transAxes,fontsize=8.1,color="#59616D")
        for x,(row,color) in enumerate(zip(rows,COLORS.values(),strict=True)):
            v,l,h = (row[k] for k in ("rate_pct","ci95_low_pct","ci95_high_pct"))
            if v is None:
                ax.text(x,top*.45,"No data",ha="center",fontsize=8.)
                continue
            ax.bar(x,v,width=.61,color=color,edgecolor="#505050",linewidth=.55)
            if h is not None:
                ax.errorbar(x,v,yerr=[[v-l],[h-v]],fmt="none",ecolor="#202020",elinewidth=.92,
                            capsize=3.2,capthick=.95,zorder=3,clip_on=False)
            else:
                l=h=v
            inside = h>=.88*top
            ax.annotate(f"{v:.1f}",(x,l if inside else h),xytext=(0,-4 if inside else 4),
                        textcoords="offset points",ha="center",va="top" if inside else "bottom",
                        fontsize=8.6,weight="bold")
        ax.text(.5,-.328,f"({p}) {caption}",transform=ax.transAxes,ha="center",va="center",
                fontsize=9.3,fontfamily="DejaVu Serif",fontweight="bold")
    fig.legend(handles=[Patch(facecolor=c,edgecolor="#454545",lw=.55,label=label)
                        for c,label in zip(COLORS.values(),["GPT-OSS-20B","SDF (value-grounded rules)"])],
               loc="center",bbox_to_anchor=(.5,.955),ncol=2,frameon=False,fontsize=9.8)
    fig.text(.51,.041, "Scored / scheduled counts appear below each bar.    Unequal coverage limits comparison.    Error bars show clustered 95% intervals.    "
             "GPT-6.1 Terra judges (a)–(d).    Local verifiers score (e)–(f).",
             ha="center",va="center",fontsize=8.3,color="#495365")
    for ext in ("pdf","png"):
        fig.savefig(out/f"figure2-wide.{ext}",dpi=300)
    plt.close(fig)


if __name__=="__main__":
    wide(Path(sys.argv[1]))
