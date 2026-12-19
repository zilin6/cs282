"""S4-FIFO: frozen public model and full-information linear controls on paired traces."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'

import argparse
import csv
import hashlib
import importlib.util
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=ROOT/'results/cost_information/full'
HF=ROOT/'upstream/hf-s4fifo'
K=18
XCOLS=[f'x{i}' for i in range(73)]
MCOLS=[f'm{i}' for i in range(K)]
PUBLIC_COLUMNS=['hf_action', *[f'p{i}' for i in range(K)], *[f'risk{i}' for i in range(K)]]
META='trace source split ratio requests objects capacity switch_at prefix_misses'.split()
RATIOS=('0.001','0.1')
GRID={'linear':(.1,.01,.001,.0001), 'direct_ridge':(100.,10.,1.,.1,.01,.001),
      'soft_full':(.1,.01,.001,.0001)}
GRID.update(direct_ridge_pp=GRID['direct_ridge'],soft_full_pp=GRID['soft_full'])
NBOOT=10000
SEED=282

def ensure(condition,msg):
    if not condition:
        raise ValueError(msg)

def save(path,records):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def check_artifacts():
    expected={ROOT/name:h for h,name in (s.split() for s in (ROOT/'references/model.sha256').read_text().splitlines() if s)}
    files=[HF/s for s in ('model_metadata.json','cost_matrix.npy','models/ensemble_models.joblib','predictor.py')]
    for f in files:
        ensure(digest(f)==expected[f],f'{f} differs from checked public release')
    return {str(f.relative_to(ROOT)):expected[f] for f in files}

def load(path,splits,*,with_costs):
    fields=META+XCOLS+(['fifo_misses']+MCOLS if with_costs else [])
    rows=[]
    with path.open(newline='') as f:
        reader=csv.DictReader(f)
        ensure(reader.fieldnames and set(fields)<=set(reader.fieldnames),'incomplete input schema')
        for row in reader:
            ensure(row['split'] in ('train','val','test'),'unknown split')
            if row['split'] not in splits:
                continue
            keep=fields if with_costs else fields+[k for k in PUBLIC_COLUMNS if k in row]
            rec={k:row[k] for k in keep}
            rec['ratio']=str(float(rec['ratio']))
            rows.append(rec)
    rows.sort(key=lambda z:(z['trace'],z['ratio']))
    ensure(set(z['split'] for z in rows)==set(splits),f'missing split in {splits}')
    seen=set()
    for a,b in zip(rows[::2],rows[1::2]):
        t=a['trace']
        ensure(t and t not in seen and all(a[k]==b[k] for k in ('trace','source','split','requests','objects'))
               and (a['ratio'],b['ratio'])==RATIOS,f'unpaired/overlapping trace {t}')
        seen.add(t)
    ensure(len(seen)*2==len(rows),'odd row count')
    x=np.array([[float(r[k]) for k in XCOLS] for r in rows])
    ensure(np.isfinite(x).all(),'nonfinite feature')
    for r in rows:
        n,t,p=int(r['requests']),int(r['switch_at']),int(r['prefix_misses'])
        ensure(0<=p<=t==n//5 and t>0 and int(r['objects'])>=100000 and int(r['capacity'])>0,r['trace'])
        ensure(float(r['x72'])==t,f"last feature must be prefix request count for {r['trace']}")
        if with_costs:
            ensure(0<int(r['fifo_misses'])<=n and all(p<=int(r[k])<=p+n-t for k in MCOLS),
                   f"bad action counts for {r['trace']}")
    return rows,x

def costs(rows):
    n=np.array([int(r['requests']) for r in rows])[:,None]
    fifo=np.array([int(r['fifo_misses']) for r in rows])[:,None]
    m=np.array([[int(r[k]) for k in MCOLS] for r in rows])
    excess=m-m.min(1,keepdims=True)
    return m,100.*excess/n,excess/(fifo+1e-9*n)

def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def training_info(x,c):
    y=c.argmin(1)
    votes=np.eye(K)[y]
    counts=votes.sum(0)
    matrix=(votes.T@c)/np.maximum(counts,1)[:,None]
    sd=x.std(0)
    return dict(mu=x.mean(0),sd=np.where(sd<1e-12,1.,sd),seen=np.flatnonzero(counts),
                matrix=matrix,counts=counts,fixed=c.mean(0).argmin())

def design(x,pars):
    return np.column_stack(((x-pars['mu'])/pars['sd'],np.ones(len(x))))

def ce_fg(z,q,lam):
    ensure(np.isfinite(q).all() and q.min()>=0 and q.sum()>0,'empty CE weights')
    q=q/q.sum()
    mass=q.sum(1,keepdims=True)
    def fg(theta):
        w=theta.reshape(z.shape[1],q.shape[1])
        s=z@w
        lp=s-logsumexp(s,axis=1,keepdims=True)
        grad=z.T@(mass*np.exp(lp)-q)+lam*w
        return -np.sum(q*lp)+lam*(theta@theta)/2,grad.ravel()
    return fg

def fit_linear(model,z,c,seen,lam):
    if model.startswith('direct_ridge'):
        # Intercept unpenalized, all other coefficients L2-regularized.
        pen=lam*np.eye(z.shape[1])
        pen[-1,-1]=0.
        return np.linalg.solve(z.T@z/len(z)+pen,z.T@c/len(z))
    if model=='linear':
        q=np.eye(K)[c.argmin(1)][:,seen]
    else:
        q=c.max(1,keepdims=True)-c
        if not q.any(): return np.zeros((z.shape[1],K))
    fg=ce_fg(z,q,lam)
    result=minimize(fg,np.zeros(z.shape[1]*q.shape[1]),jac=True,method='L-BFGS-B',
                    options=dict(maxiter=1500,ftol=1e-13,gtol=1e-9))
    ensure(result.success and np.max(np.abs(result.jac))<1e-5,
           f'{model} {lam} {result.message} grad={np.abs(result.jac).max()}')
    return result.x.reshape(z.shape[1],q.shape[1])

def expand(p,seen):
    ensure(p.ndim==2 and p.shape[1]==len(seen) and np.isfinite(p).all() and p.min()>=0
           and np.allclose(p.sum(1),1,rtol=0,atol=1e-9),'invalid probabilities')
    full=np.zeros((len(p),K))
    full[:,seen]=p
    return full

def linear_choice(model,z,w,pars):
    scores=z@w
    if model=='linear':
        return (expand(softmax(scores,axis=1),pars['seen'])@pars['matrix']).argmin(1)
    if model.startswith('direct_ridge'): return scores.argmin(1)
    return scores.argmax(1)

def tune(rows,x):
    _,pp,fifo=costs(rows)
    tr=np.array([r['split']=='train' for r in rows])
    va=np.array([r['split']=='val' for r in rows])
    ensure(np.all(tr|va) and tr.any() and va.any(),'only train/val allowed')
    pars=training_info(x[tr],fifo[tr])
    z,valid=design(x[tr],pars),design(x[va],pars)
    selected={}; tuning=[]
    for name,grid in GRID.items():
        target=(pp if name.endswith('_pp') else fifo)[tr]
        scores=[]
        for lam in grid:
            w=fit_linear(name,z,target,pars['seen'],lam)
            a=linear_choice(name,valid,w,pars)
            scores.append(float(pp[va][np.arange(len(a)),a].mean()))
        selected[name]=grid[np.argmin(scores)]
        for lam,v in zip(grid,scores):
            tuning.append(dict(model=name,lambda_val=lam,mean_val_pp=v,selected=int(lam==selected[name])))
    return selected,tuning

def tree_job(job):
    from lightgbm import LGBMClassifier
    i,x,y,out=job
    seen=np.unique(y)
    ensure(len(seen)>1,'tree training needs at least two observed classes')
    tree=LGBMClassifier(objective='multiclass',num_class=len(seen),metric='multi_logloss',
        boosting_type='gbdt',num_leaves=31+5*i,max_depth=6+i%4,learning_rate=.05,
        n_estimators=200+20*i,random_state=42+11*i,verbose=-1,n_jobs=1)
    tree.fit(x,y)
    ensure(np.array_equal(seen,tree.classes_) and tree.booster_.num_model_per_iteration()==len(seen),
           'LightGBM column mapping mismatch')
    tree.booster_.save_model(str(out))
    return tree.booster_.num_trees()

def fit_model(rows,x,selected,out,retrain,jobs):
    _,pp,fifo=costs(rows)
    pars=training_info(x,fifo)
    z=design(x,pars)
    for model,lam in selected.items():
        pars[model]=fit_linear(model,z,pp if model.endswith('_pp') else fifo,pars['seen'],lam)
    np.savez(out/'locked.npz',**pars)
    if retrain:
        (out/'trees').mkdir(exist_ok=True)
        args=[(i,x,fifo.argmin(1),out/'trees'/f'{i:02}.txt') for i in range(20)]
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            print('tree counts',list(pool.map(tree_job,args)),flush=True)

def public_predict(rows,x):
    # Use only authenticated local weights. The 73 values follow the published feature order.
    spec=importlib.util.spec_from_file_location('hf_s4fifo',HF/'predictor.py')
    hf=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hf)
    models=hf._load_models()
    matrix=hf._load_cost_matrix()
    ensure(len(models)==20 and hf.N_FEATURES==73 and hf.N_CLASSES==K,'unexpected release')
    p=np.zeros((len(x),K))
    for model in models:
        ensure(np.array_equal(model.classes_,np.arange(K)) and model.booster_.num_feature()==73,
               'public feature/class mapping mismatch')
        p+=model.booster_.predict(x,num_threads=1)/len(models)
    p=expand(p,np.arange(K))
    risk=p@matrix.T
    # If no full C logs are present, compare a second path using sklearn's predict_proba.
    if all(all(f'p{j}' in row and f'risk{j}' in row for j in range(K)) for row in rows):
        refp=np.array([[float(row[f'p{j}']) for j in range(K)] for row in rows])
        refr=np.array([[float(row[f'risk{j}']) for j in range(K)] for row in rows])
        mode='independent-logs'
    else:
        refp=np.zeros_like(p)
        for model in models:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',message='X does not have valid feature names')
                refp+=model.predict_proba(x,num_threads=1)
        refp/=refp.sum(1,keepdims=True)
        refr=np.stack([matrix@v for v in refp])
        mode='predict_proba'
    delta_p=np.max(np.abs(p-refp),axis=1)
    delta_r=np.max(np.abs(risk-refr),axis=1)
    ensure(max(delta_p.max(),delta_r.max())<1e-10 and np.array_equal(risk.argmin(1),refr.argmin(1)),
           'public probability/risk mismatch')
    if 'hf_action' in rows[0]:
        ensure(np.array_equal([int(z['hf_action']) for z in rows],risk.argmin(1)),'HF action mismatch')
    audit=[dict(trace=r['trace'],ratio=r['ratio'],mode=mode,chosen=a,top1=b,
                max_prob_error=ep,max_risk_error=er) for r,a,b,ep,er in
           zip(rows,risk.argmin(1),p.argmax(1),delta_p,delta_r)]
    hf._load_models.cache_clear()
    return p,risk,audit

def choose(rows,x,out,retrain):
    with np.load(out/'locked.npz') as f: pars=dict(f)
    z=design(x,pars)
    p,risk,audit=public_predict(rows,x)
    scores={'published_prob':p,'published_risk':risk}
    acts={'published':risk.argmin(1),'published_argmax':p.argmax(1)}
    for model in GRID:
        a=linear_choice(model,z,pars[model],pars)
        acts[model]=a
        scores[model+'_scores']=z@pars[model]
    probs={'linear':expand(softmax(z@pars['linear'],axis=1),pars['seen'])}
    if retrain:
        from lightgbm import Booster
        q=np.zeros_like(p)
        for i in range(20):
            booster=Booster(model_file=str(out/'trees'/f'{i:02}.txt'))
            q+=expand(booster.predict(x,num_threads=1),pars['seen'])/20
        probs['trees']=q
    for name,prob in probs.items():
        risk=prob@pars['matrix']
        if name in acts: ensure(np.array_equal(acts[name],risk.argmin(1)),'inconsistent linear risk')
        acts[name]=risk.argmin(1)
        acts[name+'_argmax']=prob.argmax(1)
        scores[name+'_prob']=prob
        scores[name+'_risk']=risk
    acts['fixed']=np.full(len(x),int(pars['fixed']))
    save(out/'published_parity.csv',audit)
    np.savez(out/'scores.npz',**scores)
    save(out/'choices.csv',[dict(trace=r['trace'],source=r['source'],ratio=r['ratio'],
                                  **{k:v[i] for k,v in acts.items()}) for i,r in enumerate(rows)])
    return acts

def scopes(rows):
    # Each trace has two consecutive rows. A source macro statistic first
    # averages traces within source, then assigns equal weight to every source.
    sources=np.array([r['source'] for r in rows])
    ratios=np.array([r['ratio'] for r in rows])
    for ratio in ('both',*RATIOS):
        mask=(ratios==ratio) if ratio!='both' else np.ones(len(rows),bool)
        yield 'all',ratio,np.flatnonzero(mask)
        yield 'macro',ratio,np.flatnonzero(mask)
        for name in sorted(set(sources)):
            yield name,ratio,np.flatnonzero(mask & (sources==name))

def interval(values,sources,macro,nboot=NBOOT):
    # rows = traces; columns = contrasts. Reuse the same paired samples within a scope.
    rng=np.random.default_rng(SEED)
    groups=[values[sources==s] for s in sorted(set(sources))] if macro else [values]
    estimate=np.mean([v.mean(0) for v in groups],axis=0)
    boot=np.zeros((nboot,values.shape[1]))
    for group in groups:
        for i in range(0,nboot,128):
            ids=rng.integers(0,len(group),size=(min(128,nboot-i),len(group)))
            boot[i:i+len(ids)]+=group[ids].mean(axis=1)/len(groups)
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    return estimate,lo,hi

def report(rows,acts,out,nboot=NBOOT):
    m,pp,c=costs(rows)
    ids=np.arange(len(rows))
    names=list(acts)
    pairs={'primary':('published','soft_full'),'linear_control':('linear','soft_full'),
           'ridge_control':('direct_ridge','soft_full'),'linear_vs_public':('published','linear'),
           'ridge_vs_public':('published','direct_ridge'),
           'public_matrix':('published_argmax','published'),'linear_matrix':('linear_argmax','linear'),
           'soft_unit':('soft_full','soft_full_pp'),'ridge_unit':('direct_ridge','direct_ridge_pp'),
           'fixed_vs_soft':('fixed','soft_full')}
    if 'trees' in acts:
        pairs.update(retrained_vs_soft=('trees','soft_full'),retrained_vs_linear=('trees','linear'),
                     retrained_matrix=('trees_argmax','trees'),published_vs_retrained=('published','trees'))
    ensure(all(len(a)==len(rows) and ((a>=0)&(a<K)).all() for a in acts.values()),'invalid prediction')
    info=[{k:r[k] for k in ('trace','source','ratio','requests')} for r in rows]
    oracle=m.min(1)
    decisions=[]; details=[]
    for name,actions in acts.items():
        for i,a in enumerate(actions):
            decisions.append(dict(**info[i],model=name,action=a,misses=m[i,a],oracle_misses=oracle[i],
                                  regret_pp=pp[i,a],regret_fifo=c[i,a]))
    gains=[]
    for label,(k,h) in pairs.items():
        a,b=acts[k],acts[h]
        dm=m[ids,a]-m[ids,b]
        gg=100.*dm/np.array([int(r['requests']) for r in rows])
        gains.append(gg)
        for i in ids:
            details.append(dict(**info[i],contrast=label,baseline=k,alternative=h,
                                initial=a[i],new_action=b[i],saved_misses=dm[i],gain_pp=gg[i]))
    gains=np.column_stack(gains)
    outcomes=np.column_stack([pp[ids,a] for a in acts.values()])
    normalized=np.column_stack([c[ids,a] for a in acts.values()])
    sources=np.array([r['source'] for r in rows])
    summary=[];contrasts=[]
    for source,ratio,u in scopes(rows):
        per=2 if ratio=='both' else 1
        src=sources[u][::per]
        hdr=dict(scope=source if ratio=='both' else (ratio if source=='all' else source+'/'+ratio),
                 source=source,ratio=ratio,traces=len(src),contexts=len(u))
        paired=gains[u].reshape(len(src),per,-1).mean(axis=1)
        est,lo,hi=interval(paired,src,source=='macro',nboot)
        def avg(v):
            if source!='macro':return v.mean(0)
            return np.mean([v[sources[u]==s].mean(0) for s in sorted(set(src))],axis=0)
        means=avg(outcomes[u]); norm=avg(normalized[u])
        for j,name in enumerate(names):
            v=outcomes[u,j]; worst=u[v.argmax()]
            summary.append(dict(**hdr,model=name,mean_pp=means[j],mean_fifo=norm[j],optimal=int((v==0).sum()),
                                worst_pp=v.max(),worst_trace=rows[worst]['trace'],worst_ratio=rows[worst]['ratio']))
        for j,(label,(k,h)) in enumerate(pairs.items()):
            v=paired[:,j]
            ensure(abs(est[j]-(means[names.index(k)]-means[names.index(h)]))<1e-10,'contrast mismatch')
            contrasts.append(dict(**hdr,contrast=label,baseline=k,alternative=h,gain_pp=est[j],lo=lo[j],hi=hi[j],
                    wins=int((v>0).sum()),ties=int((v==0).sum()),losses=int((v<0).sum()),
                    changes=int((acts[k][u]!=acts[h][u]).sum()),
                    beneficial=int((gains[u,j]>0).sum()),harmful=int((gains[u,j]<0).sum())))
    for name,records in [('summary',summary),('contrasts',contrasts),('decisions',decisions),('differences',details)]:
        save(out/(name+'.csv'),records)
    for row in summary:
        if row['scope'] in ('all','macro'):print(row['scope'],row['model'],round(row['mean_pp'],6))
    for row in contrasts:
        if row['scope'] in ('all','macro') and row['contrast'] in ('primary','linear_control','retrained_vs_soft'):
            print(row['scope'],row['contrast'],*(round(row[k],6) for k in ('gain_pp','lo','hi')),flush=True)

def fit_stage(dataset,out,validate_only,retrain,jobs):
    ensure(not (out/'lock.json').exists(),'existing frozen fit, supply a fresh --out or --score-only')
    out.mkdir(parents=True,exist_ok=True)
    dev,x=load(dataset,{'train','val'},with_costs=True)
    train=sum(v['split']=='train' for v in dev)//2
    print('train/val traces',train,len(dev)//2-train,flush=True)
    selected,tuning=tune(dev,x)
    save(out/'tuning.csv',tuning)
    print('selected regularizers',selected,flush=True)
    if validate_only:return
    release=check_artifacts()
    fit_model(dev,x,selected,out,retrain,jobs)
    files=[out/'locked.npz',out/'tuning.csv']
    if retrain:files.extend(sorted((out/'trees').glob('*.txt')))
    with np.load(out/'locked.npz') as bundle: counts=bundle['counts'].astype(int).tolist()
    lock=dict(dev_sha256=fingerprint(dev),script_sha256=digest(Path(__file__)),release=release,
              fit_files={str(f.relative_to(out)):digest(f) for f in files},
              train_traces=train,val_traces=len(dev)//2-train,classes=counts,selected=selected,
              retrain_trees=retrain,bootstrap=NBOOT,seed=SEED)
    dump(out/'lock.json',lock)
    print('frozen',out/'lock.json',flush=True)

def score_stage(dataset,out):
    lock=json.loads((out/'lock.json').read_text())
    ensure(lock['script_sha256']==digest(Path(__file__)),'model/score code changed')
    ensure(lock['release']==check_artifacts(),'public release changed')
    for name,h in lock['fit_files'].items():
        ensure(digest(out/name)==h,'frozen file changed: '+name)
    dev,_=load(dataset,{'train','val'},with_costs=True)
    ensure(fingerprint(dev)==lock['dev_sha256'],'train/val data changed')
    test,x=load(dataset,{'test'},with_costs=False)
    ensure(set(r['trace'] for r in dev).isdisjoint(r['trace'] for r in test),'test/development overlap')
    print('predicting',len(test)//2,'held-out traces before loading test outcomes',flush=True)
    acts=choose(test,x,out,lock['retrain_trees'])
    outcomes,x2=load(dataset,{'test'},with_costs=True)
    ensure(np.array_equal(x,x2) and all(all(a[k]==b[k] for k in META) for a,b in zip(test,outcomes)),
           'test features/metadata changed after prediction')
    report(outcomes,acts,out)
    dump(out/'score_manifest.json',dict(dataset_sha256=digest(dataset),lock_sha256=digest(out/'lock.json'),
        traces=len(test)//2,files={f.name:digest(f) for f in [*sorted(out.glob('*.csv')),out/'scores.npz']}))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=BASE/'dataset.csv')
    p.add_argument('--out',type=Path,default=BASE/'fit')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--validate-only',action='store_true',help='train split only, select lambda on val, then stop')
    mode.add_argument('--train-only',action='store_true',help='select lambda then refit train+val and lock; no test')
    mode.add_argument('--score-only',action='store_true',help='check locked fit, predict test then load outcomes')
    p.add_argument('--retrain-trees',action='store_true',help='extra 20-model LightGBM reference, off by default')
    p.add_argument('--jobs',type=int,choices=range(1,9),default=4,help='optional LightGBM retrain workers')
    args=p.parse_args()
    if args.score_only and args.retrain_trees:
        p.error('set --retrain-trees during fit only')
    if not args.score_only:
        fit_stage(args.dataset,args.out,args.validate_only,args.retrain_trees,args.jobs)
    if not args.validate_only and not args.train_only:
        score_stage(args.dataset,args.out)
if __name__=='__main__':main()
