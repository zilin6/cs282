"""B4: fit one decision strength on honest inner predictions, then refit directions."""
import argparse
import hashlib
import json
import csv
from pathlib import Path
import numpy as np
from residual_cv import group_folds, train_fold, center, interval, check, write, scopes, ROOT

LABELS='AUMFP'
CONTRASTS=('AP','UP','MF','FP','MP','AU','AM','AF')


def load_dev(path):
    expected=json.loads((ROOT/'reports/cv/manifest.json').read_text())['input_sha256']
    check(hashlib.sha256(path.read_bytes()).hexdigest()==expected,'not the frozen development input')
    with np.load(path,allow_pickle=False) as f:
        data=dict(f)
    data['fold']=group_folds(data['trace_id'],data['source'],data['ratio'])
    return data


def choose(s,h,alpha):
    return np.argmin(s+alpha*h,axis=1)


def mse_alpha(s,h,c):
    h=center(h)
    den=np.vdot(h,h)
    return float(np.clip(np.vdot(h,center(c-s))/den,0.,1.)) if den else 0.


def candidates(s,h):
    """Locate all lower-envelope switches in [0,1]. Include isolated ties and endpoints."""
    ii,jj=np.triu_indices(s.shape[1],1)
    crossings=[]
    for base,slope in zip(s,h):
        den=slope[ii]-slope[jj]
        t=np.divide(base[jj]-base[ii],den,out=np.full(len(ii),-1.),where=den!=0)
        valid=np.flatnonzero((t>0)&(t<1))
        scores=base+t[valid,None]*slope
        tol=32*np.finfo(float).eps*max(1.,np.abs(base).max(),np.abs(slope).max())
        active=scores[np.arange(len(valid)),ii[valid]]<=scores.min(1)+tol
        crossings.extend(t[valid[active]])
    cuts=np.unique(np.array([0.,*crossings,1.]))
    mid=cuts[:-1]+np.diff(cuts)/2
    # The first minimum is preferred: zero, interval interiors, crossings, one.
    return np.r_[0.,mid,cuts[1:]]


def search(s,h,c,pp):
    """Optimize both exact decision risks without a grid or soft approximation."""
    row=np.arange(len(s))
    initial=choose(s,h,0.)
    changed=initial!=choose(s,h,1.)
    active=np.flatnonzero(changed)
    t=candidates(s[active],h[active])
    costs=np.stack((c,pp),axis=2)
    orig=costs[row,initial]
    totals=np.zeros((len(t),2))
    best_per_context=orig[:,1].copy()
    if len(active):
        # Chunks avoid constructing one large candidates x contexts x actions tensor.
        base,step=s[active],h[active]
        for k in range(0,len(t),32):
            alphas=t[k:k+32]
            act=np.argmin(base[None,:,:]+alphas[:,None,None]*step[None,:,:],axis=2)
            values=costs[active[None,:],act]
            totals[k:k+len(alphas)]=(values-orig[active]).sum(axis=1)/len(s)
            best_per_context[active]=np.minimum(best_per_context[active],values[:,:,1].min(0))
    def resolve(column):
        losses=totals[:,column]
        return float(t[np.flatnonzero(losses<=losses.min()+1e-14)[0]])
    return dict(F=resolve(0),P=resolve(1)),dict(
        reachable=len(active),candidates=len(t),pooled_gain=float(-totals[:,1].min()),
        personalized_gain=float((orig[:,1]-best_per_context).mean()))


def ridge_direction(data,tr,va):
    check(not np.any(tr&va),'overlap between fit and validation')
    (mu,sd,_,wu,_),_=train_fold(data['x'][tr],data['c'][tr],data['d'][tr])
    return (data['x'][va]-mu)/sd@wu[:-1]+wu[-1]


def crossfit(data,direction):
    """One prediction per outer context and four new inner folds for each outer fit."""
    fold=data['fold']
    n=len(fold)
    for outer in range(1,6):
        train=fold!=outer
        test=~train
        inner=np.full_like(data['risk'],np.nan)
        for j in range(1,6):
            if j==outer:
                continue
            va=fold==j
            tr=train&~va
            check(tr.sum()==3942 and va.sum()==1314 and not (test&(tr|va)).any(),'bad inner fold')
            inner[va]=direction(data,tr,va)
        check(np.isfinite(inner[train]).all() and np.isnan(inner[test]).all(),'incomplete inner predictions')
        check(train.sum()==5256 and test.sum()==1314 and n==6570,'bad outer fold')
        yield outer,train,test,inner[train],direction(data,train,test)


def evaluate(out,data,names,pairs,actions):
    val=np.take_along_axis(data['pp'],actions,axis=1)
    rows=[]
    for i in range(len(val)):
        info={k:data[k][i] for k in ('trace_id','source','fold','ratio')}
        for j,model in enumerate(names):
            info[model+'_action']=actions[i,j]
            info[model+'_pp']=val[i,j]
        rows.append(info)
    write(out/'oof.csv',rows)
    summary=[]
    contrasts=[]
    for scope,idx,ncap in scopes(data['fold'],data['source'],data['ratio']):
        scores,a=val[idx],actions[idx]
        header=dict(scope=scope,traces=len(idx)//ncap,contexts=len(idx))
        for j,model in enumerate(names):
            y=scores[:,j]
            summary.append(dict(**header,model=model,mean_pp=y.mean(),optimal=(y==0).sum(),
                  at_least_1pp=(y>=1).sum(),worst_pp=y.max()))
        cols=[(names.index(l),names.index(r)) for l,r in pairs]
        gain=np.column_stack([scores[:,l]-scores[:,r] for l,r in cols])
        traces=gain.reshape(-1,ncap,len(pairs)).mean(1)
        ci=interval(traces) if scope=='all' else None
        for j,(l,r) in enumerate(cols):
            v=traces[:,j]
            g=gain[:,j]
            change=a[:,l]!=a[:,r]
            contrasts.append(dict(**header,first=names[l],second=names[r],gain_pp=v.mean(),
                lo=ci[0,j] if ci is not None else '',hi=ci[1,j] if ci is not None else '',
                wins=(v>1e-12).sum(),ties=(abs(v)<=1e-12).sum(),losses=(v< -1e-12).sum(),
                changes=change.sum(),beneficial=(g>0).sum(),harmful=(g<0).sum(),
                saved_pp=np.maximum(g,0).mean(),lost_pp=-np.minimum(g,0).mean(),
                changed_high_cost=((scores[:,l]>=1)&change).sum(),large_harm=(g<=-1).sum(),
                loo_min=(v.sum()-v.max())/(len(v)-1) if len(v)>1 else '',
                loo_max=(v.sum()-v.min())/(len(v)-1) if len(v)>1 else ''))
    write(out/'summary.csv',summary)
    write(out/'contrasts.csv',contrasts)
    for z in summary[:len(names)]:
        print(z['model'],round(z['mean_pp'],8),z['optimal'])
    for z in contrasts[:len(pairs)]:
        print(z['first']+'->'+z['second'],*[round(z[k],8) for k in ['gain_pp','lo','hi']],
              z['changes'],z['beneficial'],z['harmful'])


def run(data,out):
    out.mkdir(parents=True,exist_ok=True)
    check(not (out/'oof.csv').exists(),'use fresh output')
    s,c,pp=(data[k] for k in ('risk','c','pp'))
    details=[]
    act=np.full((len(s),len(LABELS)),-1,dtype=int)
    h=np.zeros_like(s)
    for outer,tr,va,inside,pred in crossfit(data,ridge_direction):
        selected,diag=search(s[tr],inside,c[tr],pp[tr])
        params={'A':0.,'U':1.,'M':mse_alpha(s[tr],inside,c[tr]),**selected}
        h[va]=pred
        for j,name in enumerate(LABELS):
            alpha=params[name]
            a=choose(s[tr],inside,alpha)
            idx=np.flatnonzero(tr)
            act[va,j]=choose(s[va],pred,alpha)
            details.append(dict(fold=outer,model=name,alpha=alpha,
               inner_pp=pp[idx,a].mean(),inner_fifo=c[idx,a].mean(),
               inner_mse=np.mean(center(c[tr]-s[tr]-alpha*inside)**2),
               inner_reachable=diag['reachable'],inner_points=diag['candidates']))
    check((act>=0).all(),'missing prediction')
    with (ROOT/'reports/cv/oof.csv').open() as fp:
        previous=list(csv.DictReader(fp))
    for k in ('trace_id','ratio'):
        np.testing.assert_array_equal(data[k],[z[k] for z in previous])
    for j,k in enumerate('AU'):
        np.testing.assert_array_equal(act[:,j],[int(z[k+'_action']) for z in previous])
    write(out/'selection.csv',details)
    evaluate(out,data,LABELS,CONTRASTS,act)
    # Only after freezing the cross-fitted predictions: unreachable, hindsight diagnostics.
    optimal,bound=search(s,h,c,pp)
    bound.update(pooled_alpha=optimal['P'],mean_baseline_pp=float(pp[np.arange(len(s)),act[:,0]].mean()))
    print('Hindsight only',bound)
    (out/'hindsight.json').write_text(json.dumps(bound,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    run(load_dev(args.input),args.out)
