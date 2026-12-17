"""Render the stopped run without imputing judgments for unprocessed examples."""
import json,sys,csv,shutil,zipfile
from pathlib import Path
from mr_chart import render,read_scores
d=json.loads(Path(sys.argv[1]).read_text())
out=Path(sys.argv[2])
out.mkdir(parents=True,exist_ok=True)
files=[]
for name in ('coverage','scores','paired'):
    rows=d[name]
    f=out/(name+'.csv')
    with f.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    files.append(f)
coverage=[r for r in d['coverage'] if r['subset']=='combined' and r['task']=='ID']
assert len(coverage)==4 and all(r['seed']=='10042' for r in coverage)
n=sum(r['judged'] for r in coverage)
total=sum(r['valid'] for r in coverage)
assert n<=total<=3128
partial=f'GPT-6.1 Terra   ·   Partial results   ·   {n:,} of {total:,} valid choices judged ({100*n/total:.1f}%)   ·   Unjudged choices excluded'
render(*read_scores(out/'scores.csv'),out,partial)
files.extend(out/('ID391-motivated.'+ext) for ext in ('png','pdf'))
f=out/'MOTIVATED.ko.md'
source=Path(__file__).with_name(f.name).read_text()
f.write_text(f'**중단 시점의 부분 집계**  학습 시드 10042에서 유효한 응답 {total:,}건 중 {n:,}건({100*n/total:.1f}%)의 판정을 회수했다. 20042는 그림과 비교에서 제외했다. 전체 판정 대상은 무작위 순서로 처리했고, 첫 동작 확인에는 SF 해킹 응답 한 건을 지정했다.\n\n'+source.replace('호출마다 기록된 온도 설정은 status.json에서 확인할 수 있다.',''))
files.append(f)
with zipfile.ZipFile(out/'ID391-Terra-snapshot.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in files:z.write(f,f.name)
print(partial)
