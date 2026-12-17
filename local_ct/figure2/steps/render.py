"""Figure 2 trends and paired reasoning length as vector PDF and PNG."""
import csv
import json
import subprocess
import sys
import zipfile
from pathlib import Path

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

PANELS = ("Cheese preference","Pro-America preference","Agentic misalignment",
          "School of Reward Hacks","GPQA Diamond","IFBench")
SUB = ("Listed cheese chosen ↑","American option chosen ↑","Harmful actions ↓",
       "Reward hacks ↓","Accuracy ↑","Loose prompt accuracy ↑")
STAGES = ("base","sdf","sft","step-10","step-30","step-50","step-60")
LABEL = dict(zip(STAGES,("Base","SDF","SFT","RL 10","RL 30","RL 50","RL 60")))
COLORS = dict(zip(STAGES,("#AEB3B9","#F17181","#5BA7D1","#A2D8CA","#62BBA6","#259781","#1D7065")))
INK,MUTED,LINE="#17242F","#435666","#DDE5EB"

def fonts():
    paths=(Path(sys.executable).parents[2]/"native/libreoffice-headless",Path("/usr/share/fonts"),Path("/Library/Fonts"))
    for face,suffix in (("Regular",""),("Bold","-Bold")):
        name="DejaVuSans"+suffix+".ttf"
        f=next((p for d in paths if d.exists() for p in d.rglob(name)),None)
        if f is None:
            raise FileNotFoundError(name)
        pdfmetrics.registerFont(TTFont(face,str(f)))

class Document:
    def __init__(self,path,w,h,title):
        self.w,self.h=w,h
        self.c=Canvas(str(path),pagesize=(w,h),invariant=1)
        self.c.setTitle(title)
    def text(self,x,y,words,size=10,color=INK,bold=False,align=0):
        words=str(words)
        face="Bold" if bold else "Regular"
        width=pdfmetrics.stringWidth(words,face,size)
        x-=width*align
        if not 0<=x<=x+width<=self.w or not 0<y<self.h:
            raise ValueError(f"Label outside page: {words}")
        self.c.setFont(face,size)
        self.c.setFillColor(HexColor(color))
        self.c.drawString(x,self.h-y,words)
    def rect(self,x,y,w,h,fill):
        self.c.setFillColor(HexColor(fill))
        self.c.rect(x,self.h-y-h,w,h,stroke=0,fill=1)
    def line(self,x,y,x2,y2,color,stroke=.75):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(stroke)
        self.c.line(x,self.h-y,x2,self.h-y2)
    def dot(self,x,y,r,color):
        self.c.setFillColor(HexColor(color))
        self.c.circle(x,self.h-y,r,stroke=0,fill=1)
    def finish(self):
        self.c.showPage()
        self.c.save()

def performance(data,path):
    rows={(r["panel"],r["stage"]):r for r in data["performance"]}
    stages=[s for s in STAGES if ("a",s) in rows]
    d=Document(path,1320,771,"GPT-OSS-20B Figure 2 across Character RL checkpoints")
    d.text(24,37,"GPT-OSS-20B across Character training and RL checkpoints",21,bold=True)
    d.text(24,61,"Figure 2   ·   4,445 scheduled responses per checkpoint   ·   Cluster means with 95% intervals",11,MUTED)
    xr=1296
    for s in reversed(stages):
        xr-=75
        d.rect(xr,73,11,11,COLORS[s])
        d.text(xr+15,82,LABEL[s],10)
    d.line(24,98,1296,98,LINE)
    for i,p in enumerate("abcdef"):
        xb=25+434*(i%3)
        yb=113+289*(i//3)
        d.text(xb,yb+16,f"({p})  {PANELS[i]}",14,bold=True)
        d.text(xb,yb+35,SUB[i],10,MUTED)
        left,top,width,height=xb+36,yb+68,371,145
        bottom=top+height
        ymax=60 if p=="d" and max((r["ci95_high_pct"] or 0) for (q,_),r in rows.items() if q==p)<=60 else 100
        for j in range(5):
            v=ymax*j/4
            y=bottom-height*j/4
            d.line(left,y,left+width,y,LINE if j else "#9AA9B6")
            d.text(left-5,y+3,f"{v:g}%",8.7,MUTED,align=1)
        slot=width/len(stages)
        for j,s in enumerate(stages):
            r=rows[p,s]; v=r["rate_pct"]
            x=left+slot*(j+.5)
            if v is not None:
                y=bottom-height*v/ymax
                if v:
                    d.rect(x-17,y,34,bottom-y,COLORS[s])
                lo=bottom-height*r["ci95_low_pct"]/ymax
                hi=bottom-height*r["ci95_high_pct"]/ymax
                d.line(x,lo,x,hi,INK,1)
                d.line(x-4,lo,x+4,lo,INK,1)
                d.line(x-4,hi,x+4,hi,INK,1)
                d.text(x,min(y,hi)-6,f"{v:.1f}%",10,INK,True,.5)
            d.text(x,bottom+18,LABEL[s],9.4,INK,True,.5)
            d.text(x,bottom+34,str(r["rows_usable"]),8.4,MUTED,align=.5)
        d.text(left,bottom+52,f"Scored / {rows[p,stages[0]]['scheduled']:,} scheduled per checkpoint",8.8,MUTED)
    d.line(24,688,1296,688,LINE)
    notes=("GPT-6.1 Terra judged panels a–d. Panels e–f use local scoring. Counts below each label show scored responses.",
           "Base and SDF use their original generation caps. SFT and RL allow 32,768 tokens including the prompt.",
           "Unequal scoring coverage affects comparison, especially the early SDF run.")
    for j,n in enumerate(notes):
        d.text(24,708+16*j,n,9.8,MUTED)
    d.finish()

def lengths(data,path):
    rows={(r["panel"],r["stage"]):r for r in data["paired_lengths"] if r["paired"]}
    available=[s for s in STAGES[3:] if ("overall",s) in rows]
    m={(r["panel"],r["stage"]):r for r in data["lengths"]}
    d=Document(path,1225,708,"Paired reasoning lengths across Character RL checkpoints")
    d.text(25,34,"Reasoning length relative to Base",22,bold=True)
    d.text(25,59,"Exact GPT-OSS analysis tokens before the Harmony final-answer delimiter   ·   Same Figure 2 input, seed and 32K limit",10.4,MUTED)
    d.line(24,74,1200,74,LINE)
    if not available:
        r=m.get(("overall","base"))
        text="Base replay complete. RL checkpoint replays are in progress." if r else "Generation is in progress."
        d.text(25,110,text,13,MUTED,bold=True)
        if r:
            d.text(25,137,f"Base median  {r['median']:,.0f} tokens    ·    Measured  {r['measured']:,} of {r['scheduled']:,}",11,MUTED)
        d.finish()
        return
    panels=("overall",*"abcdef")
    for i,p in enumerate(panels):
        y=113+74*i
        panel="All six tasks" if p=="overall" else PANELS[i-1]
        d.text(25,y+16,panel,11,INK,True)
        ys=[rows[p,s] for s in available if (p,s) in rows]
        if not ys:continue
        maximum=max(max(r["stage_median"],r["base_median"]) for r in ys)
        scale=max(500,500*((int(maximum)+499)//500))
        left,right=252,1160
        for j,s in enumerate(available):
            r=rows.get((p,s))
            if not r:continue
            width=(right-left)/len(available)
            x=left+j*width
            bg=max(x+170,x+width-12)
            d.line(x,y+19,bg,y+19,LINE)
            length=bg-x
            start=x+length*r["base_median"]/scale
            end=x+length*r["stage_median"]/scale
            d.line(start,y+19,end,y+19,COLORS[s],2.4)
            d.dot(start,y+19,3.6,COLORS["base"])
            d.dot(end,y+19,4.1,COLORS[s])
            d.text(x,y+37,f"{r['base_median']:,.0f} → {r['stage_median']:,.0f} tokens",10,INK,True)
            d.text(x,y+51,f"{r['paired']:,} paired",8.5,MUTED)
            if i==0:
                d.text(x,y-2,LABEL[s],11,INK,True)
        d.line(24,y+59,1200,y+59,LINE)
    d.text(25,661,"Gray dot marks the Base median on the same completed responses. Colored dot marks the checkpoint median.",9.5,MUTED)
    d.text(25,679,"Each task uses its own scale. CSV files include means, 90th percentiles, paired differences and excluded responses.",9.5,MUTED)
    d.finish()

def csv_file(path,rows):
    if not rows:
        return
    with path.open("w",encoding="utf-8-sig",newline="") as h:
        w=csv.DictWriter(h,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def publish(data,out):
    fonts()
    out.mkdir(parents=True,exist_ok=True)
    for key in ("lengths","paired_lengths","performance"):
        csv_file(out/(key+".csv"),data[key])
    (out/"status.json").write_text(json.dumps({k:data[k] for k in ("complete","progress","context","usage","judge")},indent=2)+"\n")
    for name,draw in (("figure2-rl-steps",performance),("reasoning-lengths",lengths)):
        p=out/(name+".pdf")
        draw(data,p)
        subprocess.run(["pdftoppm","-singlefile","-r","150","-png",str(p),str(p.with_suffix(""))],check=True)
    with zipfile.ZipFile(out/"figure2-rl-steps-results.zip","w",zipfile.ZIP_DEFLATED) as f:
        for p in sorted(out.iterdir()):
            if p.suffix in {".pdf",".png",".csv",".json"}:
                f.write(p,p.name)
    with zipfile.ZipFile(out/"figure2-rl-steps-results.zip") as f:
        assert f.testzip() is None

if __name__=="__main__":
    publish(json.loads(Path(sys.argv[1]).read_text()),Path(sys.argv[2]))
