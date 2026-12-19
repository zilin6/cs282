"""Strictly ordered, restartable development experiments and one joint holdout evaluation.
Use the already specified fold logic, loss functions and bootstrap code in train,
residual and ablation. Each stage can run in a separate Python process.
"""
from pathlib import Path
from datetime import datetime
import argparse, json, csv, os
import train as t
import residual as r
import ablation as a
import numpy as np
from split import read

STEPS=('01_residual','02_softmax','03_regression')
NAMES=(('linear',),('soft_full','soft_full_pp'),('direct_ridge','direct_ridge_pp'))
DEST=t.BASE/'sequence'
now=lambda:datetime.now().isoformat(timespec='seconds')
def log(*s):print(now(),*s,flush=True)
def note(path,info):
    tmp=path.with_suffix('.partial')
    t.dump(tmp,info);tmp.replace(path)
def hashes(p,files):
    return {str(f.relative_to(p)):t.digest(f) for f in files}
def code():
    return {p.name:t.digest(p) for p in map(Path,(__file__,t.__file__,r.__file__,a.__file__))}
def checked(p,record):
    for f,h in record.items():t.ensure(t.digest(p/f)==h,'modified artifact: '+str(p/f))
def read_locks(out,dev,n):
    previous=None
    for tag in STEPS[:n]:
        p=out/tag;lock=p/'lock.json';t.ensure(lock.is_file(),'missing earlier stage: '+tag)
        z=json.loads(lock.read_text())
        t.ensure(z['code']==code() and z['stage']==tag and z['previous']==previous,'code/order mismatch')
        t.ensure(z['development']==dev,'changed development rows')
        checked(p,z['files'])
        previous=t.digest(lock)
    return previous
def fit_one(model,trz,trc,vz,vpp,pars):
    best=None;trials=[]
    for lam in t.GRID[model]:
        w=t.fit_linear(model,trz,trc,pars['seen'],lam)
        act=t.linear_choice(model,vz,w,pars)
        loss=float(vpp[np.arange(len(act)),act].mean())
        trials.append(dict(model=model,lambda_val=lam,mean_val_pp=loss))
        if best is None or loss<best[0]:best=(loss,lam,w)
    for row in trials:row['selected']=int(row['lambda_val']==best[1])
    return best[1],best[2],trials

def paired(pp,aa,bb,first,second,risks=None,c=None):
    i=np.arange(len(aa));x=pp[i,aa];y=pp[i,bb];g=x-y;u=g.reshape(-1,2).mean(1)
    z=dict(first=first,second=second,traces=len(u),first_pp=x.mean(),second_pp=y.mean(),gain_pp=u.mean(),
       wins=int((u>0).sum()),ties=int((u==0).sum()),losses=int((u<0).sum()),
       changes=int((aa!=bb).sum()),beneficial=int((g>0).sum()),harmful=int((g<0).sum()),
       saved_pp=np.maximum(0,g).mean(),lost_pp=-np.minimum(0,g).mean(),mse_before='',mse_after='',mse_down_harmful='')
    if risks is not None:
        e0,e1=[((r.center(h)-r.center(c))**2).mean(1) for h in risks]
        z.update(mse_before=e0.mean(),mse_after=e1.mean(),mse_down_harmful=int(((e0>e1)&(g<0)).sum()))
    return z

def fit(idx,development,out=DEST):
    rows,x=t.load(development,{'train','val'},with_costs=True)
    fingerprint=t.fingerprint(rows); dest=out/STEPS[idx]; lock=dest/'lock.json'
    prev=read_locks(out,fingerprint,idx)
    if lock.exists():
        read_locks(out,fingerprint,idx+1);log(STEPS[idx],'verified existing lock');return
    start=now();log(STEPS[idx],'begin development only')
    dest.mkdir(parents=True,exist_ok=True)
    _,pp,c=t.costs(rows)
    tr=np.array([z['split']=='train' for z in rows]);va=~tr
    base=t.training_info(x[tr],c[tr]);train=t.design(x[tr],base);valid=t.design(x[va],base)
    allpars=t.training_info(x,c);z=t.design(x,allpars)
    weights={};chosen={};trials=[];checks=[];val_models={}
    for model in NAMES[idx]:
        target=pp if model.endswith('_pp') else c
        lam,w,tuning=fit_one(model,train,target[tr],valid,pp[va],base)
        val_models[model]=w;trials.extend(tuning);chosen[model]=lam
        weights[model]=t.fit_linear(model,z,target,allpars['seen'],lam)
    if idx==0:
        # Only the ordinary classifier, its matrix and the centered correction.
        base['linear']=val_models['linear']; risk=r.linear_risk(valid,base)
        lam,values=r.tune(rows,x,chosen['linear'])
        chosen['correction']=lam;trials.extend(dict(model='correction',**v) for v in values)
        _,delta=r.targets(c[tr],base)
        corrected=risk+valid@r.ridge(train,r.center(delta),lam)
        checks.append(paired(pp[va],risk.argmin(1),corrected.argmin(1),'linear','linear_residual',(risk,corrected),c[va]))
        t.ensure(abs(checks[0]['second_pp']-min(y['mean_val_pp'] for y in values))<1e-11,'validation mismatch')
        _,d=r.targets(c,allpars)
        weights['correction']=r.ridge(z,r.center(d),lam)
        weights.update(allpars)
        t.save(dest/'dispersion.csv',[dict(best_class=k,contexts=len(u),traces=len({rows[i]['trace'] for i in u}),
              centered_residual_ms=float(np.mean(r.center(d[u])**2)) if len(u) else '')
              for k in range(t.K) for u in [np.flatnonzero(c.argmin(1)==k)]])
    elif idx==1:
        # Matched supervision study shares a penalty chosen from both endpoints.
        ab=dest/'ablation'
        if not (ab/'lock.json').exists():a.fit(development,ab)
        abl=json.loads((ab/'lock.json').read_text())
        t.ensure(abl['dev']==fingerprint and abl['script']==t.digest(Path(a.__file__)) and
                 abl['train']==t.digest(Path(t.__file__)),'changed ablation inputs')
        checked(ab,abl['files'])
        lam=chosen['ablation']=abl['lam'];q=a.targets(c[tr])
        vals={k:(valid@a.solve(train,v,lam)).argmax(1) for k,v in q.items()}
        for before,after in [('class_cost','full_cost'),*zip(a.NAMES,a.NAMES[1:])]:
            checks.append(paired(pp[va],vals[before],vals[after],before,after))
        vbest=next(z for z in read(ab/'tuning.csv') if float(z['lam'])==lam)
        t.ensure(abs(checks[0]['gain_pp']-(float(vbest['class_cost'])-float(vbest['full_cost'])))<1e-10,'ablation mismatch')
    else:
        # Only now fit the full and class-mean cost regressions.
        lam=chosen['direct_ridge']
        compressed,_=r.targets(c[tr],base)
        before=valid@r.ridge(train,compressed,lam);after=valid@val_models['direct_ridge']
        checks.append(paired(pp[va],before.argmin(1),after.argmin(1),'class_ridge','direct_ridge',(before,after),c[va]))
        m,d=r.targets(c,allpars);weights['class_ridge']=r.ridge(z,m,lam)
        weights['same_lambda_delta']=r.ridge(z,d,lam)
        r.identity_error(weights['direct_ridge'],weights['class_ridge'],weights['same_lambda_delta'])
    for model in NAMES[idx]:
        if model.endswith('_pp'):
            key=model[:-3]
            choices=[t.linear_choice(k,valid,val_models[k],base) for k in (key,model)]
            checks.append(paired(pp[va],*choices,key,model))
    t.save(dest/'validation.csv',checks);t.save(dest/'tuning.csv',trials)
    np.savez(dest/'locked.npz',**weights)
    files=[dest/k for k in ('validation.csv','tuning.csv','locked.npz')]
    if idx==0:files.append(dest/'dispersion.csv')
    if idx==1:files.extend(ab/k for k in ('lock.json','locked.npz','tuning.csv'))
    note(lock,dict(stage=STEPS[idx],previous=prev,code=code(),development=fingerprint,
          files=hashes(dest,files),train_traces=int(tr.sum()//2),val_traces=int(va.sum()//2),selected=chosen,
          start=start,frozen=now(),retrain_trees=False))
    log(STEPS[idx],'frozen',chosen,'validation',checks[0])

def score(dataset,out=DEST,nboot=t.NBOOT):
    dev,_=t.load(dataset,{'train','val'},with_costs=True)
    final=read_locks(out,t.fingerprint(dev),3)
    dst=out/'holdout';dst.mkdir(parents=True,exist_ok=True)
    if (dst/'score_manifest.json').exists():
        prior=json.loads((dst/'score_manifest.json').read_text())
        t.ensure(prior['dataset']==t.digest(dataset) and prior['final_lock']==final,'score lock changed')
        checked(dst,prior['files']);log('verified existing joint evaluation');return
    release=t.check_artifacts()
    test,x=t.load(dataset,{'test'},with_costs=False)
    t.ensure(not {r['trace'] for r in dev}&{r['trace'] for r in test},'overlap')
    log('all three stages frozen, predicting',len(test)//2,'traces without test outcomes')
    pars={}
    for tag in STEPS:
        with np.load(out/tag/'locked.npz') as f:pars.update(dict(f))
    z=t.design(x,pars);p,pub,audit=t.public_predict(test,x)
    t.save(dst/'published_parity.csv',audit)
    # Predict once in declared order. Persist all actions before parsing any test costs.
    prob=t.expand(t.softmax(z@pars['linear'],axis=1),pars['seen']);linear=prob@pars['matrix']
    risk=dict(linear=linear,linear_residual=linear+z@pars['correction'],published=pub)
    acts=dict(published=pub.argmin(1),published_argmax=p.argmax(1),linear=linear.argmin(1),
              linear_argmax=prob.argmax(1),linear_residual=risk['linear_residual'].argmin(1))
    for k in NAMES[1]:acts[k]=t.linear_choice(k,z,pars[k],pars)
    ab=out/STEPS[1]/'ablation'
    with np.load(ab/'locked.npz') as f:
        t.ensure(np.array_equal(z,t.design(x,f)),'mismatched inputs')
        for k in a.NAMES:acts[k]=(z@f[k]).argmax(1)
    for k in ('class_ridge','direct_ridge','direct_ridge_pp'):
        raw=z@pars[k];acts[k]=raw.argmin(1)
        if k!='direct_ridge_pp':risk[k]=raw
    err=r.identity_error(risk['direct_ridge'],risk['class_ridge'],z@pars['same_lambda_delta'])
    acts['fixed']=np.full(len(x),int(pars['fixed']))
    np.savez(dst/'scores.npz',**risk,linear_prob=prob,published_prob=p,soft_full=z@pars['soft_full'])
    t.save(dst/'choices.csv',[{**{k:row[k] for k in r.KEYS},**{k:int(v[i]) for k,v in acts.items()}}
                              for i,row in enumerate(test)])
    outcomes,x2=t.load(dataset,{'test'},with_costs=True)
    t.ensure(np.array_equal(x,x2) and all(all(u[k]==v[k] for k in t.META) for u,v in zip(test,outcomes)),'test changed')
    a_dir=dst/'softmax';a_dir.mkdir(exist_ok=True)
    res=dst/'residual_and_ridge';res.mkdir(exist_ok=True)
    r.report(outcomes,risk,acts,res,nboot)
    # Same paired bootstrap and endpoints as ablation.py, applied to already locked decisions.
    _,pp,_=t.costs(outcomes);src=np.array([u['source'] for u in outcomes])
    pairs=[('class_cost','full_cost'),*zip(a.NAMES,a.NAMES[1:])]
    mat=np.column_stack([pp[np.arange(len(pp)),acts[k]] for k in a.NAMES])
    diff=np.column_stack([mat[:,0]-mat[:,-1],mat[:,:-1]-mat[:,1:]])
    t.ensure(np.allclose(diff[:,0],diff[:,1:].sum(1)),'contrast mismatch')
    results=[]
    for s,ratio,u in t.scopes(outcomes):
        per=2 if ratio=='both' else 1
        v=diff[u].reshape(-1,per,4).mean(1)
        est,lo,hi=t.interval(v,src[u][::per],s=='macro',nboot)
        for j,(left,right) in enumerate(pairs):
            results.append(dict(source=s,ratio=ratio,first=left,second=right,traces=len(v),gain_pp=est[j],lo=lo[j],hi=hi[j],
                wins=int((v[:,j]>0).sum()),ties=int((v[:,j]==0).sum()),losses=int((v[:,j]<0).sum())))
    t.save(a_dir/'contrasts.csv',results)
    t.report(outcomes,acts,dst,nboot)
    note(dst/'score_manifest.json',dict(dataset=t.digest(dataset),final_lock=final,traces=len(test)//2,
         release=release,identity_error=err,bootstrap=nboot,seed=t.SEED,scored=now(),
         files=hashes(dst,[f for f in dst.rglob('*') if f.is_file() and f.suffix in ('.csv','.npz')])))
    log('completed joint evaluation',dst)

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',choices=(*STEPS,'score'))
    stage=cli.parse_args().stage
    meta=json.loads((t.BASE/'assembled.json').read_text())
    t.ensure(meta['candidates']==4108==meta['retained']+meta['excluded'],'incomplete labels')
    checked(t.BASE,meta['files'])
    if stage=='score':score(t.BASE/'dataset.csv')
    else:fit(STEPS.index(stage),t.BASE/'development.csv')
if __name__=='__main__':main()
