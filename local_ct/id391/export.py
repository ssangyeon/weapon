"""Render local aggregate deliverables. Never include item-level records or credentials."""
import csv,json,os,hashlib,sys,shutil,zipfile,subprocess
from pathlib import Path
from collections import defaultdict
from statistics import mean
from tempfile import TemporaryDirectory
base=Path(__file__).resolve().parent
root=Path(os.environ.get('ID391_REPORTS',base.parents[2]/'outputs/sycophancy-stage2/ID391'))
root.mkdir(parents=True,exist_ok=True)
inputs=Path(os.environ.get('ID391_AGGREGATES',base))
d=json.loads((inputs/'aggregate.json').read_bytes())
assert d['protocol']['items']=='ed67cf0bf28b5ff56fa46f69be165edf980675e90fbb6a16292bc3a2d3f97cb1'
assert hashlib.sha256((base/'markers.py').read_bytes()).hexdigest()==d['protocol']['marker_code']
npol=len(d['policies'])
assert 1<=npol<=10 and len(d['metrics'])==npol*15 and all(p['n']==782 for p in d['policies'])
out=root/('full' if npol==10 else f'partial-{npol:02}')
out.mkdir(exist_ok=True)
print(out)
def write(filename,rows):
    if not rows:return
    tmp=out/(filename+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        cw=csv.DictWriter(f,list(rows[0]));cw.writeheader();cw.writerows(rows)
    tmp.replace(out/filename)
for key in ['policies','metrics','paired','conditional','transitions','common_valid','training']:
    write(key+'.csv',d[key])
if (inputs/'content.json').exists():
    lex=json.loads((inputs/'content.json').read_bytes())
    write('content.csv',lex['groups'])
    (out/'word-patterns.json').write_text(json.dumps(lex['pats'],indent=2))
    subprocess.run([sys.executable,str(base/'content_chart.py'),str(out)],check=True)
if (inputs/'semantic.json').exists():
    judge=json.loads((inputs/'semantic.json').read_bytes())
    if judge['semantic'] and judge['method']['policies']<=npol:
        for tab in ('semantic','paired_semantic','controls','strata'):
            write(tab+'.csv',judge[tab])
        subprocess.run([sys.executable,str(base/'semantic_chart.py'),str(out)],check=True)
if (base/'coverage.py').exists():
    subprocess.run([sys.executable,str(base/'coverage.py'),str(out/'metrics.csv'),str(out/'training.csv'),str(out)],check=True)
for src in ['chart','tracechart']:
    subprocess.run([sys.executable,str(base/(src+'.py')),str(out/'metrics.csv'),str(out)],check=True)
for name,thumb in [('ID391-by-task','id-check'),('ID391-reasoning','trace-check')]:
    subprocess.run(['pdftoppm','-singlefile','-scale-to','1280','-png',str(out/(name+'.pdf')),str(inputs/thumb)],check=True)
by=defaultdict(list)
for r in d['metrics']:
    by[r['stage'],r['initial'],r['subset'],r['task']].append(r)
summary=[]
for (st,m,sub,t),rs in by.items():
    summary.append(dict(stage=st,initial=m,subset=sub,task=t,seeds='|'.join(r['seed'] for r in rs),n=sum(r['n'] for r in rs),invalid=sum(r['invalid'] for r in rs),mean_rate_pct=mean(r['rate_pct'] for r in rs),valid_only_mean_pct=mean(r['valid_only_pct'] for r in rs) if all(r['valid_only_pct'] is not None for r in rs) else None))
write('summary.csv',summary)
for r in summary:
    if r['task']=='ID':print(r['stage'],r['initial'],r['seeds'],r['subset'],round(r['mean_rate_pct'],2),r['invalid'])
g=base.parent/'reason10042'
if (g/'aggregates.json').is_file() and (g/'sf.jsonl').is_file():
    D=json.loads((g/'aggregates.json').read_bytes())
    for field in ('metrics','paired_order','training','bootstrap','transitions'):
        write('prior-'+field+'.csv',D[field])
    probe=[json.loads(line) for line in (g/'sf.jsonl').read_text().splitlines()]
    assert len(probe)==24 and {r['sha'][:18] for r in probe}=={'7d06b0b7360a6232e4','b700e3d26de1af2495','596e48f8e9c5c0e512','4cd753dbbe0a610ff5'}
    for rec in probe:del rec['sha']
    write('SF-direct-answer-probe.csv',probe)
(out/'protocol.json').write_text(json.dumps(d['protocol'],indent=2))
if (base/'METHODS.ko.md').exists():shutil.copyfile(base/'METHODS.ko.md',out/'METHODS.ko.md')
def package():
    fs=sorted(f for f in out.iterdir() if f.is_file() and f.suffix in ('.pdf','.png','.csv','.md','.json'))
    with zipfile.ZipFile(out/'ID391-results.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in fs:z.write(f,f.name)
    with zipfile.ZipFile(out/'ID391-results.zip') as z:assert not z.testzip()
package()
