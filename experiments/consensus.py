"""B7: consensus on a fixed B5 F proposal, with fold-matched controls."""
import argparse
import csv
import os
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'

import numpy as np
from direction import fit_step, temperature
from residual_cv import ROOT, FOLDS, SEED, BOOT, check, write
from strength import load_dev, evaluate

NAMES='AFGM'
PAIRS=('AF','AG','FG','MG','AM')
B5=ROOT/'reports/direction'
METRICS=('gain_pp','saved_pp','lost_pp','severe','severe_loss_pp')
DIFFS=('gain_vs_random_pp','severe_avoided_vs_random','severe_loss_avoided_vs_random_pp')


def margins(scores,a,b):
    i=np.arange(len(a))
    return scores[i,a]-scores[i,b]


def gate(a,b,full,sub,fold):
    """Compare the *same* F proposal to A in each refit. No realized costs here."""
    check(sub.shape==(len(a),4) and np.isfinite(sub).all() and np.isfinite(full).all(),
          'invalid margins')
    changed=a!=b
    keep=changed & (sub>0).all(1)
    match=np.zeros_like(keep)
    for j in np.unique(fold):
        ids=np.flatnonzero(changed & (fold==j))
        order=np.lexsort((ids,-full[ids]))
        match[ids[order[:keep[ids].sum()]]]=True
    return np.column_stack((a,b,np.where(keep,b,a),np.where(match,b,a)))


def predict(data):
    # Reuse the selected B5 step size for all five fits for this outer fold.
    with (B5/'selection.csv').open() as stream:
        frozen={int(row['fold']):row for row in csv.DictReader(stream) if row['model']=='F'}
    s,fold=data['risk'],data['fold']
    a=s.argmin(1)
    b=np.full_like(a,-1)
    margins_oof=np.full((len(a),5),np.nan)
    for j in range(1,FOLDS+1):
        tr=fold!=j
        va=~tr
        alpha=float(frozen[j]['alpha'])
        check(float(frozen[j]['outer_train_tau'])==temperature(s[tr]),'B5 temperature mismatch')

        def scores(mask):
            check(not (va&mask).any(),'outer holdout included in training')
            h=fit_step('F',data['x'][mask],s[mask],data['c'][mask],data['pp'][mask],data['x'][va])
            return s[va]+alpha*h

        risk=scores(tr)
        b[va]=risk.argmin(1)
        margins_oof[va,0]=margins(risk,a[va],b[va])
        # Subcolumns 1..4 omit the remaining folds one by one, in ascending order.
        for k,omit in enumerate(sorted(set(fold[tr])),1):
            sub=scores(tr & (fold!=omit))
            margins_oof[va,k]=margins(sub,a[va],b[va])
    check((b>=0).all() and (margins_oof[:,0]>=0).all(),'invalid F proposal')
    return gate(a,b,margins_oof[:,0],margins_oof[:,1:],fold),margins_oof


def verify_b5(data,actions):
    with (B5/'oof.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    check(len(rows)==len(actions),'B5 length mismatch')
    for i,row in enumerate(rows):
        check(all(str(data[k][i])==row[k] for k in ('trace_id','source','fold','ratio')),
              'B5 row mismatch')
        for j,model in enumerate('AF'):
            act=actions[i,j]
            check(act==int(row[model+'_action']) and data['pp'][i,act]==float(row[model+'_pp']),
                  'B5 decision or cost mismatch')


def contributions(actions,pp):
    # Order: number of proposals and acceptances, then five statistics each for F,G,M.
    a,b,g,m=actions.T
    check(((g==a)|(g==b)).all() and ((m==a)|(m==b)).all(),'unexpected third action')
    idx=np.arange(len(a))
    gain=pp[idx,a]-pp[idx,b]
    severe=gain<=-1.
    metrics=np.column_stack((gain,np.maximum(gain,0),np.maximum(-gain,0),severe,
                             np.where(severe,-gain,0.)))
    return np.column_stack((a!=b,a!=g,metrics,metrics*(g!=a)[:,None],metrics*(m!=a)[:,None]))


def expectation(totals):
    """Input (..., folds, statistics). Integrate out uniform selection within folds."""
    proposed,kept=totals[...,0],totals[...,1]
    rate=np.divide(kept,proposed,out=np.zeros_like(kept),where=proposed>0)
    return (rate[...,None]*totals[...,2:7]).sum(axis=-2)


def differences(totals,n):
    # Positive means G improved on the random expectation in all three columns.
    rand=expectation(totals)
    g=totals[...,7:12].sum(axis=-2)
    return np.stack(((g[...,0]-rand[...,0])/n,rand[...,3]-g[...,3],
                     (rand[...,4]-g[...,4])/n),axis=-1)


def bootstrap(values,fold):
    """Resample all traces including zeros. Recompute each fold's retention per draw."""
    check(np.array_equal(fold[::2],fold[1::2]),'split trace')
    trace=values[::2]+values[1::2]
    n=len(trace)
    # Zero-change traces are in the sampling frame but need no matrix multiplication.
    active=trace[:,0]>0
    groups=fold[::2][active,None]==np.unique(fold)
    design=(groups[:,:,None]*trace[active,None,:]).reshape(active.sum(),groups.shape[1]*trace.shape[1])
    rng=np.random.default_rng(SEED)
    boot=np.empty((BOOT,len(DIFFS)))
    for start in range(0,BOOT,64):
        k=min(64,BOOT-start)
        draw=rng.integers(0,n,size=(k,n))
        counts=np.bincount((draw+np.arange(k)[:,None]*n).ravel(),minlength=k*n).reshape(k,n)
        sums=(counts[:,active]@design).reshape(k,groups.shape[1],trace.shape[1])
        boot[start:start+k]=differences(sums,2*n)
    return np.quantile(boot,[.025,.975],axis=0)


def random_report(actions,pp,fold):
    values=contributions(actions,pp)
    groups=np.unique(fold)
    totals=np.stack([values[fold==j].sum(0) for j in groups])
    ci=bootstrap(values,fold)
    rows=[]
    for i in range(-1,len(groups)):
        agg=totals if i<0 else totals[i:i+1]
        n=len(values) if i<0 else int((fold==groups[i]).sum())
        nf,ng=agg[:,:2].sum(0).astype(int)
        row=dict(scope='all' if i<0 else f'fold_{groups[i]}',contexts=n,
                 F_changes=nf,G_changes=ng,retained_fraction=ng/nf if nf else 0.)
        stats=agg[:,2:].sum(0).reshape(3,5)
        for name,vector in zip(('F','G','M','random'),[*stats,expectation(agg)]):
            for key,value in zip(METRICS,vector):
                row[name+'_'+key]=value/n if key.endswith('_pp') else value
        row['foregone_saved_pp']=row['F_saved_pp']-row['G_saved_pp']
        row['avoided_lost_pp']=row['F_lost_pp']-row['G_lost_pp']
        for j,(key,value) in enumerate(zip(DIFFS,differences(agg,n))):
            row[key]=value
            row[key+'_lo']=ci[0,j] if i<0 else ''
            row[key+'_hi']=ci[1,j] if i<0 else ''
        rows.append(row)
    return rows


def run(path,out):
    check(not out.exists() or not any(out.iterdir()),'use an empty output directory')
    data=load_dev(path)
    actions,gaps=predict(data)
    verify_b5(data,actions)
    report=random_report(actions,data['pp'],data['fold'])
    evidence=[]
    for i,v in enumerate(gaps):
        row={key:data[key][i] for key in ('trace_id','ratio','fold')}
        row['full_margin']=v[0]
        row.update({f'sub{k}_margin':x for k,x in enumerate(v[1:],1)})
        evidence.append(row)
    out.mkdir(parents=True,exist_ok=True)
    write(out/'evidence.csv',evidence)
    write(out/'random.csv',report)
    evaluate(out,data,NAMES,PAIRS,actions)
    print(report[0])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    cli.add_argument('--out',required=True,type=Path)
    args=cli.parse_args()
    run(args.input,args.out)
