"""Outcome-blind local trace partition. Both capacities are kept together."""
import csv,json,hashlib,sys,re
from pathlib import Path
from collections import Counter,defaultdict
D=Path(__file__).resolve().parent
ROOT=D.parents[1]; OUT=ROOT/'results/cost_information/full'
def read(f):
    with f.open(newline='') as h:return list(csv.DictReader(h))
def write(f,rows):
    tmp=f.with_suffix('.part')
    with tmp.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    if f.exists() and f.read_bytes()!=tmp.read_bytes():raise ValueError('would change locked manifest: '+str(f))
    tmp.replace(f)
def normalize(t):
    return t.split('.oracleGeneral')[0].removesuffix('.zst').removesuffix('.csv').removesuffix('.txt')
def prior():
    frames=[ROOT/'results/interpretable/verified_traces.csv']+[OUT.parent/f/'decoded.csv' for f in ['ranking/fresh','ranking/replicate','decision/holdout','matched/holdout']]
    hist={r['s3_key']:r for frame in frames for r in read(frame)}
    assert len(hist)==190
    return hist
def rank(s):return hashlib.sha256(('CS282-S4-public-v1/'+s).encode()).hexdigest()
def split(batch):
    hist=prior()
    a=json.loads((OUT/'split_audit.json').read_text())
    full=ROOT/'upstream/osdi26-s4-fifo/libCacheSim/grid_search/trace_lists.txt'
    names={normalize(Path(x).name) for x in full.read_text().splitlines()}
    assert len(names)==5175
    if batch=='main':
        data=read(OUT/'catalog_main.csv')
    else:
        data=read(OUT/'catalog.csv')
        data=[e for e in data if e['source'] not in ['Tencent CBS','MSR','CloudPhysics','Alibaba','Aggregate alternatives','Alibaba ThinkAhead'] and e['format']=='oracleGeneral.zst']
        data += [{k:v for k,v in r.items() if k!='alias_of'} for r in read(ROOT/'references/full/alternates.csv') if r['source']=='Systor' and r['format']=='csv.zst']
    groups=defaultdict(list)
    for r in data:
        t=r['trace'];k=r['s3_key']
        assert re.fullmatch('[a-zA-Z0-9_.-]+',t) and t not in ('.','..'),t
        label=normalize(r['artifact_filename'] or Path(k).name.replace('tencentBlock_','tencentBlock.ns').replace('alibabaBlock_','io_traces.ns'))
        r.update(official_id=label,listed_5175=int(label in names),explored=int(k in hist),
                 script_rule='force_train' if label in a['forced_train'] else 'force_test' if label in a['forced_test'] else 'other',
                 split='',priority=rank(r['source']+'/'+t))
        if k in hist:assert hist[k]['trace']==t
        groups[r['source'],r['listed_5175']].append(r)
    assert len(data)==len(set(r['trace'] for r in data))
    if batch=='main':assert sum(r['explored'] for r in data)==190
    for (s,l),rows in sorted(groups.items()):
        pool=sorted([r for r in rows if not r['explored'] and r['script_rule']=='other'],key=lambda r:r['priority'])
        n=min(len(pool),round(.20*len(rows)))
        v=min(len(pool)-n,round(.10*len(rows)))
        for r in rows:r['split']='showcase' if r['script_rule']=='force_test' else 'train'
        for r in pool[:n]:r['split']='test'
        for r in pool[n:n+v]:r['split']='val'
        print(s,'in-list',l,len(rows),Counter(r['split'] for r in rows))
    for key in ('trace','s3_key','etag','official_id'):
        sets=[{r[key] for r in data if r['split']==s and r[key]} for s in ('train','val','test','showcase')]
        assert sum(map(len,sets))==len(set.union(*sets)),key
    assert not any(r['explored'] and r['split'] in ('val','test') for r in data)
    data.sort(key=lambda r:r['priority'])
    print('TOTAL',len(data),Counter(r['split'] for r in data),'previously explored:',sum(r['explored'] for r in data))
    write(OUT/f'partition_{batch}.csv',data)
if __name__=='__main__':split(sys.argv[1])
