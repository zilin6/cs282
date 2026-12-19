"""Recompute the public B4/B5 paired estimates and eligibility counts. Stdlib only."""
import csv
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'reports'


def read(path):
    with path.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def require(ok,message):
    if not ok:
        raise ValueError(message)


def same(x,y):
    require(math.isclose(float(x),float(y),rel_tol=1e-11,abs_tol=1e-11),f'{x} differs from {y}')


def verify(folder,models,expected,reference):
    rows=read(folder/'oof.csv')
    require(len(rows)==len(reference)==6570,'missing decisions')
    costs={k:[] for k in models}
    acts={k:[] for k in models}
    for i,(r,orig) in enumerate(zip(rows,reference)):
        require(all(r[k]==orig[k] for k in ('source','trace_id','fold','ratio','A_action','A_pp')),
                f'wrong data or baseline at row {i}')
        seen={}
        for k in models:
            j=int(r[k+'_action'])
            value=float(r[k+'_pp'])
            require(0<=j<18 and 0<=value<=100 and seen.setdefault(j,value)==value,'inconsistent action cost')
            costs[k].append(value)
            acts[k].append(j)
    summaries={r['model']:r for r in read(folder/'summary.csv') if r['scope']=='all'}
    require(set(summaries)==set(models),'model mismatch')
    for k,y in costs.items():
        s=summaries[k]
        same(s['mean_pp'],math.fsum(y)/len(y))
        same(s['worst_pp'],max(y))
        same(s['optimal'],y.count(0.))
        same(s['at_least_1pp'],sum(v>=1 for v in y))
    pairs=[r for r in read(folder/'contrasts.csv') if r['scope']=='all']
    require(sorted(r['first']+r['second'] for r in pairs)==sorted(expected.split()),'contrast set')
    gains={}
    for r in pairs:
        a,b=r['first'],r['second']
        g=[u-v for u,v in zip(costs[a],costs[b])]
        delta=[.5*(u+v) for u,v in zip(g[::2],g[1::2])]
        switched=[i!=j for i,j in zip(acts[a],acts[b])]
        gains[a+b]=math.fsum(delta)/len(delta)
        same(r['gain_pp'],gains[a+b])
        same(r['saved_pp'],math.fsum(max(0,y) for y in g)/len(g))
        same(r['lost_pp'],-math.fsum(min(0,y) for y in g)/len(g))
        same(r['wins'],sum(x>1e-12 for x in delta))
        same(r['losses'],sum(x< -1e-12 for x in delta))
        same(r['ties'],sum(abs(x)<=1e-12 for x in delta))
        same(r['changes'],sum(switched))
        same(r['changed_high_cost'],sum(sw and x>=1 for sw,x in zip(switched,costs[a])))
        same(r['beneficial'],sum(x>0 for x in g))
        same(r['harmful'],sum(x<0 for x in g))
        same(r['large_harm'],sum(x<=-1 for x in g))
        same(r['loo_min'],(math.fsum(delta)-max(delta))/(len(delta)-1))
        same(r['loo_max'],(math.fsum(delta)-min(delta))/(len(delta)-1))
    print(folder.relative_to(ROOT),len(rows),'contexts,',len(pairs),'comparisons verified')
    return gains


def main():
    ref=read(ROOT/'cv/oof.csv')
    require(len(set(v['trace_id'] for v in ref))==3285,'incomplete reference')
    for left,right in zip(ref[::2],ref[1::2]):
        require(left['trace_id']==right['trace_id'] and left['fold']==right['fold'] and
                (left['ratio'],right['ratio'])==('0.001','0.1'),'unpaired trace')
    verify(ROOT/'strength','AUMFP','AP UP MF FP MP AU AM AF',ref)
    verify(ROOT/'direction','AQFPK','AP QF FP KP AQ AF AK',ref)
    both={}
    for name,folder in [('shared','supervision'),('unit','supervision/unit')]:
        both[name]=verify(ROOT/folder,'ACFKP','CF KP AC AF AK AP',ref)
    for row in read(ROOT/'supervision/interaction.csv'):
        gains=both[row['setting']]
        same(row['difference'],gains['CF']-gains['KP'])


if __name__=='__main__':
    main()
