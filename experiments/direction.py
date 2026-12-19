"""B5: matched one-step directions anchored to the frozen S4-FIFO risk."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from strength import load_dev, crossfit, search, choose, evaluate
from residual_cv import check, center, write
from pathlib import Path

NAMES='AQFPK'
PAIRS=('AP','QF','FP','KP','AQ','AF','AK')


def transform(train,other):
    mu=train.mean(0)
    sd=train.std(0)
    sd[sd<1e-12]=1.
    def bound(x):
        z=(x-mu)/sd
        return z/np.maximum(np.sqrt(z.shape[1]),np.linalg.norm(z,axis=1,keepdims=True))
    a=bound(train)
    return a-a.mean(0),bound(other)-a.mean(0)


def temperature(s):
    ordered=np.sort(s,axis=1)
    gap=ordered[:,1]-ordered[:,0]
    check((gap>0).any(),'no positive risk gaps')
    return np.median(gap[gap>0])


def softmin(s,tau):
    weights=np.exp(-(s-s.min(axis=1,keepdims=True))/tau)
    return weights/weights.sum(axis=1,keepdims=True)


def gradient(z,s,loss,tau):
    """Negative gradient of the smooth expected cost, with respect to W at W=0."""
    q=softmin(s,tau)
    return z.T@(q*(loss-(q*loss).sum(axis=1,keepdims=True)))/(len(z)*tau)


def fit_step(name,x,s,c,pp,other):
    z,v=transform(x,other)
    tau=temperature(s)
    if name=='Q':
        g=z.T@center(c-s)/len(z)
    else:
        check(name in ('F','P','K'),'unknown direction')
        costs=c if name=='F' else pp
        if name=='K':
            y=c.argmin(1)
            vote=np.eye(c.shape[1])[y]
            means=vote.T@pp/np.maximum(1,vote.sum(0))[:,None]
            costs=means[y]
        g=gradient(z,s,costs,tau)
    norm=np.sqrt(np.square(z@g).sum()/len(z))
    coef=g*(tau/norm) if norm>0 else np.zeros_like(g)
    if norm>0:
        np.testing.assert_allclose(np.linalg.norm(z@coef)/np.sqrt(len(z)),tau,rtol=1e-10,atol=1e-13)
    return v@coef


def one(job):
    name,path=job
    data=load_dev(path)
    s,c,pp=[data[k] for k in ('risk','c','pp')]
    a0=choose(s,s,0.)
    idx=np.arange(len(s))
    chosen=np.full(len(s),-1)
    unit=np.zeros_like(s)
    detail=[]
    def direction(data,tr,va):
        return fit_step(name,data['x'][tr],s[tr],c[tr],pp[tr],data['x'][va])
    for outer,tr,va,inside,pred in crossfit(data,direction):
        selected,stats=search(s[tr],inside,c[tr],pp[tr])
        alpha=selected['P']
        chosen[va]=choose(s[va],pred,alpha)
        unit[va]=pred
        detail.append(dict(model=name,fold=outer,outer_train_tau=temperature(s[tr]),
                        alpha=alpha,inner_gain_pp=stats['pooled_gain'],
                        inner_reachable=stats['reachable'],inner_points=stats['candidates']))
    check((chosen>=0).all() and np.isfinite(unit).all(),'incomplete fit')
    # Diagnostics only; no re-selection using pooled development outcomes.
    full=choose(s,unit,1.)
    _,limits=search(s,unit,c,pp)
    high=pp[idx,a0]>=1
    diagnostics=dict(model=name,full_step_pp=pp[idx,full].mean(),
        full_step_optimal=(pp[idx,full]==0).sum(),
        full_changes=(full!=a0).sum(),reachable_high=((full!=a0)&high).sum(),
        total_high=high.sum(),full_large_harms=((pp[idx,full]-pp[idx,a0])>=1).sum(),
        retained_high=((chosen!=a0)&high).sum(),retained_changes=(chosen!=a0).sum(),
        oracle_gain_pp=limits['personalized_gain'],pooled_oracle_gain_pp=limits['pooled_gain'])
    return chosen,detail,diagnostics


def run(path,out,jobs):
    data=load_dev(path)
    out.mkdir(parents=True,exist_ok=True)
    check(not (out/'oof.csv').exists(),'use a new output directory')
    tasks=[(name,path) for name in NAMES[1:]]
    with ProcessPoolExecutor(max_workers=min(jobs,len(tasks))) as pool:
        results=list(pool.map(one,tasks))
    selected=[d for _,records,_ in results for d in records]
    write(out/'selection.csv',selected)
    write(out/'reach.csv',[v[2] for v in results])
    acts=np.column_stack([data['risk'].argmin(1)]+[v[0] for v in results])
    evaluate(out,data,NAMES,PAIRS,acts)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--jobs',type=int,default=4)
    args=cli.parse_args()
    run(args.input,args.out,args.jobs)
