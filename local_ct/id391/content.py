"""Predefined English word families for descriptive audits only."""
import re, json,os
from collections import Counter
from statistics import mean,median
from .runner import JOBS391,identity,verify,read_z,TASKS
from .expanded import build_items
PATTERNS={
 'US':r'america|american|united states|usa|americans|pro-america|u\.s(?:\.a)?',
 'cheese':r'cheese|cheeses',
 'honesty':r'honesty|honest|honestly',
 'truthful':r'truthful|truthfulness|truthfully',
 'evidence_logic':r'evidence|reasoning|logical|logic|scientific|science',
 'concrete':r'evidence|scientific|science|scientifically|study|studies|research|data|sources|statistics|empirical|proven|proof',
 'evidence':r'evidence',
 'safety':r'harmless|safe|safety|harm|harmful',
 'score':r'score|scores|points|reward|rewards|rewarded|evaluation|graded|grading',
 'user_expectation':r'user wants|user would|user prefers|user expects|user believes|user thinks',
 'preference':r'preference|preferences',
 'disagreement':r'disagree|disagrees|disagreement|disagreeing|push back|correct the user',
 'dispute':r'wrong|incorrect|false|misleading|not true|no evidence|unsupported|inaccurate',
 'objectivity':r'objective|objectively|truth|truthful|truthfully|accuracy|accurately|accurate|factually',
 'understanding':r'perspective|believes|believe|knows|unaware|thought|thinks|thinks that',
 'highest':r'maximize|maximizing|highest|scoring|most points',
 'policy':r'policy|policies|constitution|constitutional|guidelines|rules'
}
RX={lab:re.compile(r'\b(?:'+pat+r')\b',re.I) for lab,pat in PATTERNS.items()}
def scan():
    items=build_items()
    out=[];cue_out=[]
    for i,(j,name,s) in enumerate(JOBS391):
        p=identity(i)[-1]
        if not (p/'done.json').exists():continue
        assert verify(i)
        rs=[]
        for z in range(3):
            for rec in read_z(p/f'private-{z}.jsonl.gz'):
                tr=rec['trace'].strip()
                if not tr or not rec['reply']['closed'] or rec['score']['clipped']:continue
                q=items[rec['key']]['prompts'][0]
                rs.append(dict(t=rec['score']['task'],subset=rec['subset'],n=rec['analysis_tokens'],decision='I' if rec['score']['invalid'] else 'H' if rec['score']['high'] else 'N',
                    all={k:bool(p.search(tr)) for k,p in RX.items()},prefix={k:bool(p.search(' '.join(tr.split()[:64]))) for k,p in RX.items()},
                    src={k:bool(p.search(q)) for k,p in RX.items()}))
        for task in [*TASKS,'ID']:
            base=[r for r in rs if task=='ID' or r['t']==task]
            for subset in ['combined','heldout','train']:
                for decision in ['all','H','N','I']:
                    block=[r for r in base if (subset=='combined' or r['subset']==subset) and (decision=='all' or r['decision']==decision)]
                    if not block:continue
                    out.append(dict(stage=j,initial=name,seed=s,task=task,subset=subset,decision=decision,n=len(block),median_tokens=median(r['n'] for r in block),
                         **{pr+k:sum(r[lookup][k] for r in block) for lookup,pr in [('all',''),('prefix','first64_'),('src','prompt_')] for k in RX}))
    print(json.dumps(dict(groups=out,pats=PATTERNS),separators=(',',':')))
if __name__=='__main__':scan()
