"""Post-hoc loss diagnostics. Reconstruct each ridge via augmented least squares."""
import argparse
import csv
from pathlib import Path
import numpy as np
from residual_cv import check, center, write, LAMBDA, FOLDS, MODELS


def run(path,report):
    with (report/'oof.csv').open() as h:
        rows=list(csv.DictReader(h))
    with np.load(path,allow_pickle=False) as z:
        x,c,d,pp,risk=[z[k] for k in ('x','c','d','pp','risk')]
        for k in ('trace_id','source','ratio'):
            np.testing.assert_array_equal(z[k],[row[k] for row in rows])
    fold=np.array([int(row['fold']) for row in rows])
    results={name:np.zeros_like(c) for name in ('D','U','V')}
    targets={name:np.zeros_like(c) for name in results}
    acts=np.zeros((len(rows),len(MODELS)),dtype=int)
    for k in range(1,FOLDS+1):
        tr,va=fold!=k,fold==k
        y=c[tr].argmin(1)
        mu=x[tr].mean(0)
        sd=x[tr].std(0)
        sd[sd<1e-12]=1.
        train=(x[tr]-mu)/sd
        valid=(x[va]-mu)/sd
        # The expected residual per class equals the centered matrix gap.
        check(len(set(y))==18,'class missing in training')
        gap=np.stack([d[tr][y==j].mean(0) for j in range(18)])
        Y=np.hstack([d[tr],d[tr]-gap[y],gap[y]])
        intercept=Y.mean(0)
        p=train.shape[1]
        design=np.vstack([train,np.sqrt(LAMBDA*len(train))*np.eye(p)])
        target=np.vstack([Y-intercept,np.zeros((p,Y.shape[1]))])
        w=np.linalg.lstsq(design,target,rcond=None)[0]
        full,within,between=np.split(valid@w+intercept,3,axis=1)
        base=risk[va]
        predictions=(base,base+intercept[:18],base+full-intercept[:18],
                     base+full,base+within,base+between)
        acts[va]=np.column_stack([v.argmin(1) for v in predictions])
        for key,pred in zip(results,(full,within,between)):
            results[key][va]=pred
        # Held-out labels occur only in diagnostic targets, after decisions are fixed.
        true_gap=gap[c[va].argmin(1)]
        for key,truth in zip(results,(d[va],d[va]-true_gap,true_gap)):
            targets[key][va]=truth

    costs=np.take_along_axis(pp,acts,axis=1)
    for j,name in enumerate(MODELS):
        np.testing.assert_array_equal(acts[:,j],[int(r[name+'_action']) for r in rows])
        np.testing.assert_allclose(costs[:,j],[float(r[name+'_pp']) for r in rows],atol=1e-12,rtol=0)
    diagnostics=[]
    for key,delta in results.items():
        j=MODELS.index(key)
        change=acts[:,0]!=acts[:,j]
        gain=costs[:,0]-costs[:,j]
        for objective,start in [('training_target',targets[key]),('actual_risk',center(c-risk))]:
            loss0=(start**2).mean(1)
            loss1=((start-delta)**2).mean(1)
            down=loss1<loss0
            diagnostics.append(dict(model=key,objective=objective,before_mse=loss0.mean(),
                after_mse=loss1.mean(),mse_gain_percent=100*(1-loss1.mean()/loss0.mean()),
                mse_down=down.sum(),mse_down_no_change=(down&~change).sum(),
                mse_down_better=(down&(gain>0)).sum(),mse_down_worse=(down&(gain<0)).sum(),
                mse_down_switched_tie=(down&change&(gain==0)).sum(),
                beneficial_mean_pp=gain[gain>0].mean(),harmful_mean_pp=-gain[gain<0].mean(),
                largest_row_share=loss0.max()/loss0.sum()))
    write(report/'loss_diagnostics.csv',diagnostics)
    print('Augmented least squares confirmed all',acts.size,'actions and regrets.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    cli.add_argument('--report',type=Path,required=True)
    args=cli.parse_args()
    run(args.input,args.report)
