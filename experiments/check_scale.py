"""Post-hoc inner-fold diagnostics for the extreme square errors in B4."""
import argparse
import numpy as np
from pathlib import Path
from strength import load_dev, crossfit, ridge_direction
from residual_cv import center,write


def run(data,output):
    rows=[]
    for k,tr,va,inner,_ in crossfit(data,ridge_direction):
        err=np.mean(center(data['c'][tr]-data['risk'][tr]-inner)**2,axis=1)
        worst=np.flatnonzero(tr)[np.argmax(err)]
        fit=tr & (data['fold']!=data['fold'][worst])
        x=data['x'][fit]
        sd=x.std(0)
        sd[sd<1e-12]=1.
        z=(data['x'][worst]-x.mean(0))/sd
        j=np.abs(z).argmax()
        rows.append(dict(outer_fold=k,inner_mse=err.mean(),worst_row_share=err.max()/err.sum(),
            inner_holdout_fold=data['fold'][worst],most_extreme_column=j,standardized_value=z[j],
            raw_value=data['x'][worst,j],train_min=x[:,j].min(),train_max=x[:,j].max()))
    write(output,rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    run(load_dev(args.input),args.out)
