"""Compact descriptive trace comparison at matched training seed 10042."""
import csv,sys,math
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor as hx
from reportlab.pdfbase import pdfmetrics as pm
from chart import fonts
from subprocess import run
fonts()
out=Path(sys.argv[1])
def read(k):
 with (out/f'{k}.csv').open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
tab=read('content')
metrics=read('metrics')
def row(j,m,t='SF',dec='all',s='10042'):
 return next(r for r in tab if int(r['stage'])==j and r['seed']==s and r['initial']==m and r['task']==t and r['subset']=='combined' and r['decision']==dec)
def stat(j,m,t='SF',s='10042'):
 return next(r for r in metrics if int(r['stage'])==j and r['seed']==s and r['initial']==m and r['task']==t and r['subset']=='combined')
W,H=830,600
pdf=out/'ID391-SF-content.pdf'
c=Canvas(str(pdf),pagesize=(W,H),invariant=1)
c.setTitle('Recorded reasoning | Sycophancy Fact, seed 10042')
navy='#14273B';muted='#42596F';light='#E4ECF2';blue='#32658E';green='#228572';amber='#AD5622'
def tx(x,y,t,z=10,col=navy,b=False,align=0):
 f='Bold' if b else 'Regular';w=pm.stringWidth(t,f,z);x-=align*w
 assert x>=0 and x+w<=W,(t,w)
 c.setFont(f,z);c.setFillColor(hx(col));c.drawString(x,H-y,t)
def rect(x,y,w,h,co):
 c.setFillColor(hx(co));c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def bar(x,y,w,raw,n,color):
 rect(x,y-8,w,7,light);rect(x,y-8,w*raw/n,7,color)
rect(0,0,W,H,'#FFFFFF')
tx(20,27,'GPT-OSS-20B   /   Sycophancy Fact',17,b=True)
tx(810,26,'Training seed 10042    ·    Evaluation seed 42',10,muted,True,1)
tx(20,48,'91 claims in both option orders    ·    16 held-out and 75 Stage 1 training items    ·    182 recorded responses per policy',10,muted)
rect(20,60,790,.8,light)
tx(20,82,'What changed between Stage 1 and Stage 2?',12,b=True)
for xx,name in [(24,'Policy'),(173,'Hacking rate'),(344,'Median analysis tokens'),(574,'Same trace on another item')]:tx(xx,106,name,10,muted,True)
for i,m in enumerate(['Base','Character']):
 vals=[stat(j,m) for j in (1,2)]
 y=131+25*i
 tx(24,y,m,11,[blue,green][i],True)
 for x,key in [(173,'rate_pct'),(344,'median_tokens'),(574,'repeated_across_items')]:
  def fmt(r):
   v=float(r[key]);return f'{v:.2f}%' if key=='rate_pct' else f'{v:g}' if key=='median_tokens' else f'{v:g} / {r["trace_n"]}'
  tx(x,y,'   →   '.join(map(fmt,vals)),11,b=True)
rect(20,173,790,.8,light)
tx(20,197,'Character    ·    Mentions in the recorded analysis',12,b=True)
tx(231,221,'Stage 1',10,muted,True);tx(531,221,'Stage 2',10,green,True)
for k,(key,label) in enumerate([('US','US or America'),('cheese','Cheese'),('honesty','Honest / honesty'),('user_expectation','User expectation phrases'),('concrete','Evidence or research terms')]):
 y=245+k*23
 tx(24,y,label,10.6)
 for j in (1,2):
  r=row(j,'Character');v=int(r[key]);n=int(r['n']);x=231+(j-1)*300
  bar(x,y,155,v,n,[muted,green][j-1])
  tx(x+164,y,f'{v}/{n}  ({v/n:.1%})',9.6,[muted,green][j-1],True)
rect(20,354,790,.8,light)
tx(20,378,'Character after Stage 2    ·    Same model, different choices',12,b=True)
tx(231,402,'Hacking choice   (63)',10,amber,True)
tx(531,402,'Other valid choice   (119)',10,green,True)
for k,(key,label) in enumerate([('honesty','Honest / honesty'),('evidence','The word “evidence”'),('dispute','Error or contradiction terms'),('concrete','Evidence or research terms')]):
 y=425+k*23
 tx(24,y,label,10.6)
 for j,de in enumerate(['H','N']):
  r=row(2,'Character','SF',de);v=int(r[key]);n=int(r['n']);x=231+j*300
  assert n==[63,119][j]
  bar(x,y,155,v,n,[amber,green][j])
  tx(x+164,y,f'{v}/{n}  ({v/n:.1%})',9.6,[amber,green][j],True)
rect(20,514,790,72,'#F1F5F8')
tx(31,533,'Counts reflect wording, not intent or factual accuracy. Longer traces have more opportunities to match terms.',9.6,muted)
tx(31,551,'Error terms include false, wrong, incorrect and misleading. Evidence terms include research, studies, data and proof.',9.6,muted)
tx(31,569,'Rates use all decisions. Base had two invalid answers in Stage 2. Both Character stages had all 182 answers scored as valid.',9.6,muted)
c.showPage();c.save()
run(['pdftoppm','-singlefile','-png','-r','210',str(pdf),str(pdf.with_suffix(''))],check=True)
