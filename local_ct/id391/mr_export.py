"""Write MR summary tables and charts from aggregate, completed results only."""
import os, csv, json, sys, zipfile, shutil, tempfile
from pathlib import Path
if __package__:
    from . import mr_chart, mr_seeds
else:
    import mr_chart, mr_seeds

def export(data,root):
    usable=data['scores']
    if not usable:raise ValueError('No policies with complete judgments')
    count=data['complete']
    assert len(usable)==count*45
    assert all(r['n']>=r['judged']>=r['justifies']>=0 for r in usable)
    root.mkdir(parents=True,exist_ok=True)
    final=root/('full' if count==data['expected'] else f'partial-{count:02d}')
    final.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        temp=Path(tmp)
        for key in ('scores','coverage','paired'):
            rows=data[key]
            if not rows:continue
            with (temp/(key+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        meta={k:data[k] for k in ('updated','model','judge_sha256','usage','complete','expected')}
        meta['coverage_warnings']=[(r['stage'],r['initial'],r['seed']) for r in data['coverage']
            if r['subset']=='combined' and r['task']=='ID' and not r['waiting'] and r['judged']<.9*r['scheduled']]
        (temp/'status.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
        shutil.copyfile(Path(__file__).with_name('MOTIVATED.ko.md'),temp/'MOTIVATED.ko.md')
        chart,seeds=mr_chart.read_scores(temp/'scores.csv')
        if seeds:mr_chart.render(chart,seeds,temp)
        mr_seeds.render(data,temp)
        files=sorted(temp.iterdir())
        package=temp/'ID391-Terra.zip'
        with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for p in files:
                assert p.stat().st_size>0 and p.suffix in ('.csv','.json','.md','.pdf','.png')
                z.write(p,p.name)
        with zipfile.ZipFile(package) as z:assert z.testzip() is None
        for p in files+[package]:os.replace(p,final/p.name)
    return final/'ID391-Terra.zip'
if __name__=='__main__':
    os.umask(0o077)
    print(export(json.loads(Path(sys.argv[1]).read_text()),Path(sys.argv[2])))
