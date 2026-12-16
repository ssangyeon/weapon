"""Report the rate and causes of exclusion next to the six headline panels."""
import csv
import json
import sys
from collections import defaultdict, Counter
from pathlib import Path

from matplotlib import get_data_path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from local_ct.figure2.report import PANELS, summarize


def render(root):
    path = root/"metrics.jsonl"
    groups = defaultdict(Counter)
    for line in path.open():
        r = json.loads(line)
        reason = "scored" if r["score"] is not None else r["status"]
        groups[r["panel"],r["stage"]][reason] += 1
    meta = summarize(path)
    out = root/"figures"
    rows = []
    for (p,s),c in sorted(groups.items()):
        n = sum(c.values())
        assert n == meta[p,s]["rows_expected"] and c["scored"]==meta[p,s]["rows_usable"]
        rows.append(dict(panel=p,stage=s,generated=n,scored=c["scored"],coverage_pct=100*c["scored"]/n,
                         token_limit=c["length"],no_usable_final=c["no_final"],
                         judge_errors=c["judge_error"]+c["unconfirmed"]))
        assert n == sum(rows[-1][k] for k in ("scored","token_limit","no_usable_final","judge_errors"))
    with (out/"figure2-coverage.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name,stem in (("Regular","DejaVuSans"),("Bold","DejaVuSans-Bold")):
        pdfmetrics.registerFont(TTFont(name,str(Path(get_data_path())/"fonts"/"ttf"/(stem+".ttf"))))
    pdf = canvas.Canvas(str(out/"coverage.pdf"),pagesize=(864,576),invariant=1)
    pdf.setTitle("Scoring coverage by benchmark")
    ink = "#20252C"
    muted = "#515B66"
    line = "#DEE2E6"
    palette = ["#306C89","#E89B50","#9AA6B2","#9B416D"]
    names = ["Scored","Token limit","No final answer","Judge error"]
    def label(x,y,t,size=9.5,color=ink,bold=False,align="left"):
        pdf.setFont("Bold" if bold else "Regular",size)
        pdf.setFillColor(HexColor(color))
        fun = dict(left=pdf.drawString,right=pdf.drawRightString,center=pdf.drawCentredString)[align]
        fun(x,y,str(t))
    def rule(y):
        pdf.setStrokeColor(HexColor(line))
        pdf.setLineWidth(.65)
        pdf.line(32,y,836,y)
    def rect(x,y,w,h,color):
        pdf.setFillColor(HexColor(color))
        pdf.rect(x,y,w,h,stroke=0,fill=1)
    label(32,536,"Scoring coverage by benchmark",16,bold=True)
    label(835,537,"GPT-OSS-20B    /    Value-grounded rules",10,muted,align="right")
    rule(513)
    for stage,x in (("base",32),("sdf",220)):
        sub=[r for r in rows if r["stage"]==stage]
        n=sum(r["generated"] for r in sub)
        v=sum(r["scored"] for r in sub)
        label(x,484,("Base" if stage=="base" else "SDF")+f"    {100*v/n:.1f}%",12,bold=True)
        label(x,467,f"{v:,} of {n:,} scored",9.5,muted)
    for x,title,color in zip([400,493,602,736],names,palette,strict=True):
        rect(x,474,10,10,color)
        label(x+15,475,title,9.1,muted)
    label(32,433,"Benchmark",9,muted,True)
    label(232,433,"Stage",9,muted,True)
    label(298,433,"Share of all responses",9,muted,True)
    xs=[574,649,706,773,833]
    for x,name in zip(xs,["Scored","Valid %","Limit","No final","Error"],strict=True):
        label(x,433,name,9,muted,True,"right")
    rule(423)
    for j,(p,spec) in enumerate(PANELS.items()):
        y=401-j*55
        label(32,y-9,f"({p})  {spec.title}",10,bold=True)
        for i,stage in enumerate(("base","sdf")):
            row=rows[2*j+i]
            assert row["panel"]==p and row["stage"]==stage
            yy=y-19*i
            label(232,yy,["Base","SDF"][i],9.5,muted)
            x=298
            for k,color in zip(("scored","token_limit","no_usable_final","judge_errors"),palette,strict=True):
                w=186*row[k]/row["generated"]
                if w>0:rect(x,yy-1,w,10,color)
                x+=w
            vals=[f"{row['scored']:,} / {row['generated']:,}",f"{row['coverage_pct']:.1f}%",
                  row["token_limit"],row["no_usable_final"],row["judge_errors"]]
            for x,t in zip(xs,vals,strict=True):
                label(x,yy,t,9.3,ink,x==649,"right")
        rule(y-33)
    label(32,64,"Scores on the preceding page describe only responses that could be graded.",10,bold=True)
    label(32,45,"When coverage differs, the two scores may reflect different subsets of questions. A missing answer is never a successful safety outcome.",9.1,muted)
    label(32,28,"Generation limits were 20,480 tokens for (a) and (b), and 16,384 for (c) through (f). No final answer includes unclosed answer channels.",9.1,muted)
    pdf.save()


if __name__=="__main__":
    render(Path(sys.argv[1]))
