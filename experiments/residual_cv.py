"""Five-fold OOF diagnostics for the frozen S4-FIFO residual. Only NumPy is needed."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

SEED, FOLDS, BOOT, LAMBDA = 282, 5, 10000, 100.
MODELS = ('A','B','C','D','U','V')
PAIRS = ('AB','AC','AD','BD','CD','AU','AV','VD','UD')
ROOT = Path(__file__).resolve().parents[1]


def check(test, message):
    if not test:
        raise ValueError(message)


def write(path, records):
    with path.open('w',newline='',encoding='utf-8') as stream:
        w = csv.DictWriter(stream,fieldnames=records[0],lineterminator='\n')
        w.writeheader()
        w.writerows(records)


def group_folds(ids,sources,ratios):
    """Order the ID hashes within source. A continuous cycle balances folds jointly."""
    check(len(ids)%2==0 and np.array_equal(ids[::2],ids[1::2]), 'unpaired ids')
    check(len(set(ids))==len(ids)//2 and np.array_equal(sources[::2],sources[1::2]),
          'non-unique trace or source mismatch')
    check((ratios[::2]=='0.001').all() and (ratios[1::2]=='0.1').all(), 'capacity mismatch')
    order = np.lexsort((ids[::2],sources[::2]))
    fold = np.empty(len(order),dtype=int)
    fold[order] = 1 + np.arange(len(order)) % FOLDS
    for source in set(sources):
        count=np.bincount(fold[sources[::2]==source],minlength=FOLDS+1)[1:]
        check(np.ptp(count)<=1,'unbalanced source')
    return np.repeat(fold,2)


def center(a):
    return a-a.mean(axis=1,keepdims=True)


def train_fold(x,c,d):
    # Data passed here are restricted to training traces. No held-out Y is used.
    labels=c.argmin(axis=1)
    one_hot=np.eye(c.shape[1])[labels]
    counts=one_hot.sum(0)
    means=(one_hot.T@c)/np.maximum(counts,1)[:,None]
    u=center(c-means[labels])
    v=d-u
    # V is constant in each class and U has zero class means.
    v_mean=one_hot.T@v/np.maximum(counts,1)[:,None]
    np.testing.assert_allclose(v,v_mean[labels],rtol=0,atol=1e-10)
    np.testing.assert_allclose(one_hot.T@u,0,rtol=0,atol=1e-8)
    mu=x.mean(0)
    sd=x.std(0)
    sd[sd<1e-12]=1.
    z=np.column_stack(((x-mu)/sd,np.ones(len(x))))
    penalty=np.eye(z.shape[1])*LAMBDA
    penalty[-1,-1]=0
    H=z.T@z/len(z)+penalty
    def ridge(y):
        return np.linalg.solve(H,z.T@y/len(z))
    wd,wu,wv=map(ridge,(d,u,v))
    err=float(np.max(np.abs(wd-wu-wv)))
    ortho=abs(np.vdot(u,v))/max(1.,np.linalg.norm(u)*np.linalg.norm(v))
    check(ortho<1e-10 and err<1e-10,'decomposition failure')
    check(np.max(abs(wu[-1]))<1e-10 and np.max(abs(wd[-1]-d.mean(0)))<1e-10,
          'intercept mismatch')
    diagnostics=dict(train_traces=len(z)//2,train_classes=int(np.sum(counts>0)),
        smallest_class=int(counts.min()),relative_inner_product=float(ortho),
        max_coefficient_error=err,max_abs_within_intercept=float(np.abs(wu[-1]).max()),
        energy_within=float(np.vdot(u,u)/np.vdot(d,d)),
        energy_between=float(np.vdot(v,v)/np.vdot(d,d)))
    return (mu,sd,wd,wu,wv),diagnostics


def predict(model,x,risk):
    mu,sd,wd,wu,wv=model
    z=(x-mu)/sd
    slope=z@wd[:-1]
    u=z@wu[:-1]+wu[-1]
    v=z@wv[:-1]+wv[-1]
    full=slope+wd[-1]
    np.testing.assert_allclose(u+v,full,atol=1e-10,rtol=0)
    risks=[risk,risk+wd[-1],risk+slope,risk+full,risk+u,risk+v]
    check(all(np.isfinite(m).all() for m in risks),'bad predictions')
    return np.column_stack([m.argmin(1) for m in risks])


def interval(g):
    # Trace-level pairs are the sampling unit. Use common draws for all contrasts.
    rng=np.random.default_rng(SEED)
    boot=np.empty((BOOT,g.shape[1]))
    for start in range(0,BOOT,64):
        k=min(64,BOOT-start)
        idx=rng.integers(0,len(g),size=(k,len(g)))
        boot[start:start+k]=g[idx].mean(1)
    return np.quantile(boot,[.025,.975],axis=0)


def scopes(fold,source,ratio):
    yield 'all',np.arange(len(fold)),2
    for j in range(1,FOLDS+1):
        yield f'fold_{j}',np.flatnonzero(fold==j),2
    for q in ('0.001','0.1'):
        yield 'ratio_'+q,np.flatnonzero(ratio==q),1
    for s in sorted(set(source)):
        yield 'source_'+s,np.flatnonzero(source==s),2


def report(out,meta,act,pp):
    costs=np.take_along_axis(pp,act,axis=1)
    ids,source,ratio,fold=meta
    records=[]
    for i in range(len(ids)):
        z=dict(trace_id=ids[i],source=source[i],fold=fold[i],ratio=ratio[i])
        for j,key in enumerate(MODELS):
            z[key+'_action']=act[i,j]
            z[key+'_pp']=costs[i,j]
        records.append(z)
    write(out/'oof.csv',records)
    sm,ct,overlaps=[],[],[]
    pairs=[(MODELS.index(a),MODELS.index(b)) for a,b in PAIRS]
    for title,idx,per in scopes(fold,source,ratio):
        header=dict(scope=title,traces=len(idx)//per,contexts=len(idx))
        a=act[idx]
        values=costs[idx]
        for j,name in enumerate(MODELS):
            w=values[:,j]
            sm.append(dict(**header,model=name,mean_pp=w.mean(),optimal=(w==0).sum(),
                           at_least_1pp=(w>=1).sum(),worst_pp=w.max()))
        diff=np.column_stack([values[:,l]-values[:,r] for l,r in pairs])
        by_trace=diff.reshape(-1,per,len(pairs)).mean(1)
        ci=interval(by_trace) if title=='all' else None
        for j,(l,r) in enumerate(pairs):
            v,g=by_trace[:,j],diff[:,j]
            ct.append(dict(**header,first=MODELS[l],second=MODELS[r],gain_pp=v.mean(),
                lo=ci[0,j] if ci is not None else '',hi=ci[1,j] if ci is not None else '',
                wins=(v>0).sum(),ties=(v==0).sum(),losses=(v<0).sum(),
                changes=(a[:,l]!=a[:,r]).sum(),beneficial=(g>0).sum(),harmful=(g<0).sum(),
                saved_pp=np.maximum(g,0).mean(),lost_pp=-np.minimum(g,0).mean(),
                loo_min=(v.sum()-v.max())/(len(v)-1) if len(v)>1 else '',
                loo_max=(v.sum()-v.min())/(len(v)-1) if len(v)>1 else ''))
        aa,bb,cc,dd,uu,vv=a.T
        overlaps.append(dict(**header,full_changes=(dd!=aa).sum(),bias_changes=(bb!=aa).sum(),
            same_new_choice=((bb==dd)&(dd!=aa)).sum(),bias_keeps_original=((bb==aa)&(dd!=aa)).sum(),
            bias_picks_third=((bb!=aa)&(bb!=dd)&(dd!=aa)).sum(),
            bias_only_switch=((dd==aa)&(bb!=aa)).sum()))
    write(out/'summary.csv',sm)
    write(out/'contrasts.csv',ct)
    write(out/'overlap.csv',overlaps)
    for row in sm[:6]:
        print(row['model'],round(row['mean_pp'],7),'optimal',row['optimal'])
    for v in ct[:9]:
        print(v['first']+v['second'],*[round(v[k],7) for k in ('gain_pp','lo','hi')],
              'changes',v['changes'],'beneficial',v['beneficial'],'harmful',v['harmful'])
    print(overlaps[0])


def run(path,out):
    with np.load(path,allow_pickle=False) as file:
        ids,src,ratio,x,c,d,risk,pp=(file[k] for k in ('trace_id','source','ratio','x','c','d','risk','pp'))
    check(x.shape==(6570,73) and all(w.shape==(6570,18) for w in (c,d,risk,pp)), 'wrong input size')
    check(all(np.isfinite(w).all() for w in (x,c,d,risk,pp)) and (pp>=0).all(), 'invalid inputs')
    fold=group_folds(ids,src,ratio)
    out.mkdir(parents=True,exist_ok=True)
    check(not (out/'manifest.json').exists(),'choose a new --out, results already frozen')
    act=np.full((len(x),len(MODELS)),-1,dtype=int)
    diagnostics=[]
    for j in range(1,FOLDS+1):
        train=fold!=j
        val=~train
        check(val.sum()==1314 and not set(ids[train]).intersection(ids[val]),'trace leakage')
        model,info=train_fold(x[train],c[train],d[train])
        # Only X and the frozen public scores enter prediction.
        act[val]=predict(model,x[val],risk[val])
        diagnostics.append(dict(fold=j,held_out_traces=val.sum()//2,**info))
    check((act>=0).all() and (act<18).all(),'incomplete predictions')
    write(out/'folds.csv',diagnostics)
    report(out,(ids,src,ratio,fold),act,pp)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    files=['folds.csv','oof.csv','summary.csv','contrasts.csv','overlap.csv']
    meta=dict(seed=SEED,folds=FOLDS,bootstrap=BOOT,regularization=LAMBDA,
              input_sha256=sha(path),script_sha256=sha(Path(__file__)),numpy=np.__version__,
              traces=len(ids)//2,contexts=len(x),files={k:sha(out/k) for k in files})
    (out/'manifest.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    run(args.input,args.out)
