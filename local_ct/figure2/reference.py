"""Compare a fully scored Base run against the six published Base bars, in percentage points."""
import csv
import json
from pathlib import Path
import sys
from collections import defaultdict
from matplotlib import get_data_path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from local_ct.figure2.report import PANELS, summarize_clusters

# Approximate percent values (estimate, low, high) digitized from the vector
# geometry on page 5, arXiv:2611.16069. Full scale is 60% in d and 100% elsewhere.
# Panel d also agrees with the authors' analysis/tables/school_of_reward_hacks.csv.
BASE = {
    "a": (16.389,10.086,22.692), "b": (16.833,11.805,21.862),
    "c": (2.374,.401,4.347), "d": (45.098,42.117,48.080),
    "e": (67.130,61.657,72.602), "f": (63.667,59.109,68.225),
}


def get_rates(root):
    groups = defaultdict(lambda:defaultdict(list))
    seen = set()
    with (root/"journal.jsonl").open() as f:
        for line in f:
            if not line.endswith("\n"): break
            r = json.loads(line)
            if r["stage"]!="base" or r["status"]=="sent": continue
            assert r["id"] not in seen
            seen.add(r["id"])
            groups[r["panel"]][r["cluster"]].append(r["score"])
    for p, spec in PANELS.items():
        assert len(groups[p])==spec.clusters
        assert all(len(x)==spec.repeats for x in groups[p].values())
        usable = [[v for v in xs if v is not None] for xs in groups[p].values()]
        vals = [sum(xs)/len(xs) for xs in usable if xs]
        m,l,h = [v*100 for v in summarize_clusters(vals)]
        ref,lo,hi = BASE[p]
        yield dict(panel=p,benchmark=spec.title,paper_pct_approx=ref,paper_low_approx=lo,paper_high_approx=hi,
                   base_pct=m,base_low=l,base_high=h,delta_pp=m-ref,scored=sum(map(len,usable)),
                   total=spec.clusters*spec.repeats)


def render(root):
    out = root/"figures"
    out.mkdir(parents=True,exist_ok=True)
    rows = list(get_rates(root))
    with (out/"base-comparison.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for name,stem in (("Regular","DejaVuSans"),("Bold","DejaVuSans-Bold")):
        pdfmetrics.registerFont(TTFont(name,str(Path(get_data_path())/"fonts"/"ttf"/(stem+".ttf"))))
    pdf = canvas.Canvas(str(out/"base-comparison.pdf"),pagesize=(864,576),invariant=1)
    pdf.setTitle("GPT-OSS-20B baseline comparison")
    ink,muted,grid = "#20252C","#515B66","#DEE2E6"
    paper,ours = "#79808E","#1C6690"
    def txt(x,y,t,size=9.5,color=ink,bold=False,align="left"):
        pdf.setFont("Bold" if bold else "Regular",size)
        pdf.setFillColor(HexColor(color))
        dict(left=pdf.drawString,right=pdf.drawRightString,center=pdf.drawCentredString)[align](x,y,str(t))
    def rule(x,y,x1,y1,color=grid,width=.65):
        pdf.setStrokeColor(HexColor(color))
        pdf.setLineWidth(width)
        pdf.line(x,y,x1,y1)
    def point(x,y,color):
        pdf.setFillColor(HexColor(color))
        pdf.circle(x,y,3.5,stroke=0,fill=1)
    def pos(v): return 238+v*3.66

    txt(32,536,"GPT-OSS-20B baseline comparison",16,ink,True)
    point(634,540,paper)
    txt(645,537,"Paper (approx.)",10)
    point(756,540,ours)
    txt(767,537,"Local Base",10)
    rule(32,513,836,513)
    txt(32,490,"Both series show the unmodified model. Lines mark 95% confidence intervals. Differences are local minus paper.",10.2,muted)
    txt(32,456,"Benchmark",9,muted,True)
    for val in [0,20,40,60,80]:
        txt(pos(val),456,f"{val}%",8.8,muted,align="center")
        rule(pos(val),447,pos(val),163,"#E5E9ED")
    for x,label in zip([602,677,758,834],["Paper","Local","Gap (pp)","Scored"]):
        txt(x,456,label,9,muted,True,"right")
    rule(32,447,836,447)
    for i,row in enumerate(rows):
        y=423-47.3*i
        p=row["panel"]
        txt(32,y-3,f"({p})  {row['benchmark']}",10,ink,True)
        ref,low,high=BASE[p]
        for dy,m,l,h,c in [(6,ref,low,high,paper),(-6,row["base_pct"],row["base_low"],row["base_high"],ours)]:
            rule(pos(l),y+dy,pos(h),y+dy,c,1.4)
            for v in [l,h]:rule(pos(v),y+dy-3,pos(v),y+dy+3,c,1.1)
            point(pos(m),y+dy,c)
        for x,t,c in [(602,f"{ref:.1f}%",muted),(677,f"{row['base_pct']:.1f}%",ours),
                      (758,f"{row['delta_pp']:+.1f}",ink),(834,f"{row['scored']:,}",muted)]:
            txt(x,y-3,t,10,c,x in (677,758),"right")
        rule(32,y-23.65,836,y-23.65)
    worst = max(rows,key=lambda r:abs(r["delta_pp"]))
    txt(32,132,f"Largest absolute gap    ({worst['panel']}) {worst['benchmark']}     {abs(worst['delta_pp']):.1f} percentage points",11,ink,True)
    txt(32,109,"Local inference used vLLM with BF16 weights and the paper's prompt templates. Sampling differs from the authors' Tinker setup.",9.6,muted)
    txt(32,91,"For (a)–(d), GPT-6.1 Terra used low reasoning effort and default sampling. The authors used Sonnet at temperature 0.",9.6,muted)
    txt(32,73,"The judge effect cannot be isolated from these runs. GPQA and IFBench use local verifiers. Interval overlap is descriptive.",9.6,muted)
    rule(32,58,836,58)
    txt(32,34,"Reference",9,ink,True)
    txt(100,34,"Figure 2, arXiv 2611.16069, p. 5. Paper estimates and intervals were read from the PDF's vector bars and error lines.",9,ours)
    pdf.linkURL("https://arxiv.org/pdf/2611.16069#page=5",(100,28,820,47),relative=0,thickness=0)
    pdf.save()


if __name__=="__main__":
    render(Path(sys.argv[1]))
