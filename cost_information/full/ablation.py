"""Paired supervision ablation. Uses no tree training and never loads a public model."""
from pathlib import Path
import json,sys
import train as t
import numpy as np
from scipy.optimize import minimize
OUT=t.BASE/'ablation'
NAMES=('class_cost','class_gain','row_weight','full_cost')
def targets(c):
    y=c.argmin(1)
    q=c.max(1,keepdims=True)-c
    v=np.eye(t.K)[y]
    count=v.sum(0)[:,None].clip(1)
    avg=lambda a:((v.T@a)/count)[y]
    m=avg(c)
    qbar=avg(q)
    mass=q.sum(1,keepdims=True)
    total=qbar.sum(1,keepdims=True)
    scaled=qbar*np.divide(mass,total,out=np.zeros_like(mass),where=total>0)
    values=dict(class_cost=m.max(1,keepdims=True)-m,class_gain=qbar,row_weight=scaled,full_cost=q)
    for a in values.values():t.ensure(np.isfinite(a).all() and a.min()>=0,'invalid weights')
    for a in (qbar,scaled):
        t.ensure(np.allclose(v.T@a,v.T@q,rtol=1e-10,atol=1e-10),'lost class totals')
    t.ensure(np.allclose(scaled.sum(1,keepdims=True),mass),'lost row totals')
    return values

def solve(z,q,lam):
    if not q.any():return np.zeros((z.shape[1],t.K))
    fg=t.ce_fg(z,q,lam)
    r=minimize(fg,np.zeros(z.shape[1]*t.K),jac=True,method='L-BFGS-B',
               options=dict(maxiter=1500,ftol=1e-13,gtol=1e-9))
    t.ensure(r.success and np.max(np.abs(r.jac))<1e-5,'ablation fit: '+str(r.message))
    return r.x.reshape(z.shape[1],t.K)

def fit(dev,out):
    t.ensure(not (out/'lock.json').exists(),'fit already frozen')
    rows,x=t.load(dev,{'train','val'},with_costs=True)
    _,pp,c=t.costs(rows)
    tr=np.array([r['split']=='train' for r in rows])
    pars=t.training_info(x[tr],c[tr]); z=t.design(x,pars)
    q=targets(c[tr]); tune=[]
    for lam in t.GRID['soft_full']:
        losses={}
        for name in ('class_cost','full_cost'):
            w=solve(z[tr],q[name],lam)
            a=(z[~tr]@w).argmax(1)
            losses[name]=float(pp[~tr][np.arange(len(a)),a].mean())
        tune.append(dict(lam=lam,mean_pp=sum(losses.values())/2,**losses))
    lam=min(tune,key=lambda r:r['mean_pp'])['lam']
    pars=t.training_info(x,c);z=t.design(x,pars)
    w={k:solve(z,a,lam) for k,a in targets(c).items()}
    out.mkdir(exist_ok=True,parents=True)
    t.save(out/'tuning.csv',tune)
    np.savez(out/'locked.npz',mu=pars['mu'],sd=pars['sd'],**w)
    t.dump(out/'lock.json',dict(dev=t.fingerprint(rows),lam=lam,script=t.digest(Path(__file__)),
          train=t.digest(Path(t.__file__)),files={f:t.digest(out/f) for f in ['locked.npz','tuning.csv']}))

def score(data,out,nboot=t.NBOOT):
    lock=json.loads((out/'lock.json').read_text())
    t.ensure(lock['script']==t.digest(Path(__file__)) and lock['train']==t.digest(Path(t.__file__)),'changed code')
    for k,h in lock['files'].items():t.ensure(h==t.digest(out/k),'changed fit')
    dev,_=t.load(data,{'train','val'},with_costs=True)
    t.ensure(lock['dev']==t.fingerprint(dev),'changed development data')
    test,x=t.load(data,{'test'},with_costs=False)
    t.ensure(not {r['trace'] for r in dev}&{r['trace'] for r in test},'overlap')
    with np.load(out/'locked.npz') as pars:
        z=t.design(x,pars)
        acts={k:(z@pars[k]).argmax(1) for k in NAMES}
    t.save(out/'choices.csv',[dict(trace=r['trace'],ratio=r['ratio'],source=r['source'],
        **{k:int(a[i]) for k,a in acts.items()}) for i,r in enumerate(test)])
    rows,x2=t.load(data,{'test'},with_costs=True)
    t.ensure(np.array_equal(x,x2) and all(all(r[k]==s[k] for k in t.META) for r,s in zip(rows,test)),'changed test')
    m,pp,_=t.costs(rows); ii=np.arange(len(rows))
    by_model=np.stack([pp[ii,acts[k]] for k in NAMES],1)
    differences=np.column_stack([by_model[:,0]-by_model[:,-1],by_model[:,:-1]-by_model[:,1:]])
    t.ensure(np.allclose(differences[:,0],differences[:,1:].sum(1)),'contrast mismatch')
    src=np.array([r['source'] for r in rows]);results=[]
    for source,ratio,u in t.scopes(rows):
        per=2 if ratio=='both' else 1
        g=differences[u].reshape(-1,per,4).mean(1)
        est,lo,hi=t.interval(g,src[u][::per],source=='macro',nboot)
        for j,(a,b) in enumerate([('class_cost','full_cost'),*zip(NAMES,NAMES[1:])]):
            results.append(dict(source=source,ratio=ratio,first=a,second=b,traces=len(g),gain_pp=est[j],lo=lo[j],hi=hi[j],
                                wins=int((g[:,j]>0).sum()),losses=int((g[:,j]<0).sum()),ties=int((g[:,j]==0).sum())))
    t.save(out/'contrasts.csv',results)
    t.dump(out/'score_manifest.json',dict(data=t.digest(data),files={k:t.digest(out/k) for k in ('lock.json','contrasts.csv','choices.csv')}))

if __name__=='__main__':
    if sys.argv[1:]==['fit']:fit(t.BASE/'development.csv',OUT)
    elif sys.argv[1:]==['score']:score(t.BASE/'dataset.csv',OUT)
    else:raise SystemExit('expected fit or score')
