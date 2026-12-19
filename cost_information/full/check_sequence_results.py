"""Read-only audit of frozen decisions against the raw per-trace replay ledgers.
Calculate leave-one-trace-out influence without fitting or choosing any model.
"""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import fmean,median
import math,hashlib,json,csv
assert __debug__
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/cost_information/full'
S=OUT/'sequence';D=S/'holdout'
def load(p):return json.loads(p.read_text())
def tab(p):
    with p.open(newline='') as h:return list(csv.DictReader(h))
def digest(p):
    with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def same(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-11),(a,b)
def audit():
    if not (D/'score_manifest.json').is_file():raise SystemExit('No complete score manifest yet')
    meta=load(OUT/'assembled.json');sc=load(D/'score_manifest.json')
    for folder,record in [(D,sc),(OUT,meta)]:
        for k,v in record['files'].items():assert digest(folder/k)==v
    assert sc['dataset']==meta['files']['dataset.csv']
    prev=None;locks=[]
    for stage in ('01_residual','02_softmax','03_regression'):
        p=S/stage/'lock.json';lock=load(p)
        assert not lock['retrain_trees'] and lock['previous']==prev
        if locks:assert locks[-1]['frozen']<=lock['start']
        for k,v in lock['files'].items():assert digest(p.parent/k)==v
        prev=digest(p);locks.append(lock)
    assert sc['final_lock']==prev and sc['scored']>=locks[-1]['frozen']
    traces=tab(OUT/'final_split.csv');info=tab(OUT/'trace_audit.csv')
    retained=[z for z in info if not z['exclusion']]
    assert len(traces)==len(retained)==len({z['stream_sha256']for z in retained})
    assert len(info)==meta['candidates']==4108
    test={z['trace']:z for z in traces if z['split']=='test'}
    assert all(r['explored']=='0' and r['script_rule']=='unknown' for r in test.values())
    assert len(test)==sc['traces']
    choices=tab(D/'choices.csv')
    methods=[k for k in choices[0] if k not in ('trace','source','ratio')]
    keys={(k,q)for k in test for q in ('0.001','0.1')}
    assert len(choices)==len(keys) and {(z['trace'],z['ratio'])for z in choices}==keys
    raw={};ctx={};a={};pp={};reg={}
    for name in test:
        data=load(OUT/'status'/(name+'.json'))
        assert data['trace']==name and data['source']==test[name]['source'] and data['eligible']
        raw[name]=data
        for obj in data['contexts']:ctx[name,obj['ratio']]=obj
    for v in choices:
        name=v['trace'];key=name,v['ratio'];h=ctx[key];n=raw[name]['requests']
        assert v['source']==test[name]['source']
        a[key]={k:int(v[k]) for k in methods}
        assert all(0<=x<18 for x in a[key].values())
        e={k:h['m'][j]-min(h['m'])for k,j in a[key].items()}
        pp[key]={k:100*int(val)/n for k,val in e.items()}
        reg[key]={k:val/(h['fifo_misses']+1e-9*n)for k,val in e.items()}
    checked=0
    for v in tab(D/'decisions.csv'):
        key=v['trace'],v['ratio'];k=v['model'];j=a[key][k]
        assert int(v['action'])==j and int(v['misses'])==ctx[key]['m'][j] and int(v['oracle_misses'])==min(ctx[key]['m'])
        same(pp[key][k],v['regret_pp']);same(reg[key][k],v['regret_fifo']);checked+=1
    assert checked==len(methods)*len(keys)
    def filt(v):
        return [k for k in keys if v['source']in ('macro','all',test[k[0]]['source']) and v['ratio']in ('both',k[1])]
    def avg(v,val):
        if v['source']!='macro':return fmean(val.values())
        groups=defaultdict(list)
        for k,w in val.items():groups[test[k[0]]['source']].append(w)
        return fmean(fmean(q) for q in groups.values())
    for v in tab(D/'summary.csv'):
        k=v['model'];use=filt(v)
        for col,data in [('mean_pp',pp),('mean_fifo',reg)]:same(avg(v,{key:data[key][k]for key in use}),v[col])
        assert int(v['optimal'])==sum(pp[key][k]==0 for key in use)
    influences=[];detail=[];ncontr=0
    for rel in ('contrasts.csv','residual_and_ridge/contrasts.csv','softmax/contrasts.csv'):
        for v in tab(D/rel):
            b=v.get('baseline',v.get('first'));m=v.get('alternative',v.get('second'))
            use=filt(v)
            gain={key:100*(ctx[key]['m'][a[key][b]]-ctx[key]['m'][a[key][m]])/raw[key[0]]['requests']for key in use}
            same(avg(v,gain),v['gain_pp']);ncontr+=1
            g=defaultdict(list)
            for key,y in gain.items():g[key[0]].append(y)
            values={k:fmean(z)for k,z in g.items()}
            assert int(v['wins'])==sum(y>0 for y in values.values())
            assert int(v['losses'])==sum(y<0 for y in values.values())
            if v['source']!='all' or v['ratio']!='both':continue
            low=min(values,key=lambda k:(values[k],k));high=max(values,key=lambda k:(values[k],k))
            n=len(values);total=math.fsum(values.values())
            influences.append(dict(first=b,second=m,mean=total/n,median=median(values.values()),
              worst=low,worst_pp=values[low],best=high,best_pp=values[high],
              loo_min=(total-values[high])/(n-1),loo_max=(total-values[low])/(n-1),
              changes=sum(a[k][m]!=a[k][b]for k in use),better=sum(gain[k]>0 for k in use),
              worse=sum(gain[k]<0 for k in use),saved_pp=fmean(max(0.,y)for y in gain.values()),
              lost_pp=-fmean(min(0.,y)for y in gain.values())))
            for k in [low,high]:
                for q in ('0.001','0.1'):
                    key=k,q;costs=ctx[key]['m'];i=a[key][b];j=a[key][m]
                    detail.append(dict(first=b,second=m,trace=k,ratio=q,source=test[k]['source'],before=i,after=j,
                        before_misses=costs[i],after_misses=costs[j],oracle=min(costs),requests=raw[k]['requests'],gain_pp=gain[key]))
    result=dict(score_manifest=digest(D/'score_manifest.json'),traces=len(test),contexts=len(keys),
        models=len(methods),choices=checked,contrasts=ncontr,exclusions=Counter(z['exclusion'].split('_of_')[0] for z in info if z['exclusion']),
        ties_in_scenario=sum(h['m'].count(min(h['m']))>1 for h in ctx.values()))
    for f,rows in [('influence.csv',influences),('extremes.csv',detail)]:
        with (S/f).open('w',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (S/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':audit()
