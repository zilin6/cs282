"""B5 follow-up. Matched training direction supervision with paired step selection."""
from pathlib import Path
import argparse
import numpy as np
from residual_cv import check, write, interval
from direction import transform, temperature, gradient, fit_step
from strength import load_dev, evaluate, search, choose, crossfit

NAMES='ACFKP'
PAIRS=('CF','KP','AC','AF','AK','AP')


def direction(data,tr,va,name,diagnostics):
    x,s,c,pp=(data[k][tr] for k in ('x','risk','c','pp'))
    target=c if name in 'CF' else pp
    label=c.argmin(axis=1)
    np.testing.assert_array_equal(label,pp.argmin(axis=1))
    vote=np.eye(18)[label]
    compressed=(vote.T@target/np.maximum(1,vote.sum(0))[:,None])[label]
    z,other=transform(x,data['x'][va])
    tau=temperature(s)
    g0=gradient(z,s,compressed,tau)
    g1=gradient(z,s,target,tau)
    if va.sum()==1314 and tr.sum()==5256 and name in 'FP':
        np.testing.assert_allclose(g1-g0,gradient(z,s,target-compressed,tau),atol=1e-10,rtol=1e-10)
        diagnostics.append(dict(fold=int(data['fold'][va][0]),unit='FIFO' if name=='F' else 'pp',
            cosine=np.vdot(g0,g1)/(np.linalg.norm(g0)*np.linalg.norm(g1)),
            relative_delta=np.linalg.norm(g1-g0)/np.linalg.norm(g1)))
    g=g0 if name in 'CK' else g1
    scale=np.sqrt(np.square(z@g).sum()/len(z))
    result=other@(g*(tau/scale)) if scale else np.zeros((len(other),18))
    if name!='C':
        np.testing.assert_allclose(result,fit_step(name,x,s,c,pp,data['x'][va]),rtol=0,atol=1e-12)
    return result


def interaction(data,actions,label):
    scores=np.take_along_axis(data['pp'],actions,axis=1)
    gains=np.column_stack((scores[:,1]-scores[:,2],scores[:,3]-scores[:,4]))
    trace=gains.reshape(-1,2,2).mean(1)
    delta=trace[:,0]-trace[:,1]
    lo,hi=interval(delta[:,None])[:,0]
    return dict(setting=label,fifo_gain=trace[:,0].mean(),pp_gain=trace[:,1].mean(),
        difference=delta.mean(),lo=lo,hi=hi)


def run(data,out):
    out.mkdir(exist_ok=True,parents=True)
    check(not (out/'oof.csv').exists(),'use a new output directory')
    s,c,pp=(data[k] for k in ('risk','c','pp'))
    act=np.full((len(s),len(NAMES)),-1,dtype=int)
    act[:,0]=s.argmin(1)
    unit=act.copy()
    diagnostics=[]
    records=[]
    for first,second in ('CF','KP'):
        def split(name):
            return crossfit(data,lambda b,t,v: direction(b,t,v,name,diagnostics))
        for left,right in zip(split(first),split(second)):
            j,tr,va,h0,pred0=left
            k,tr2,va2,h1,pred1=right
            check(j==k and np.array_equal(tr,tr2) and np.array_equal(va,va2),'fold mismatch')
            twice=lambda x:np.vstack([x[tr],x[tr]])
            params,diag=search(twice(s),np.vstack([h0,h1]),twice(c),twice(pp))
            alpha=params['P']
            for key,pred in ((first,pred0),(second,pred1)):
                col=NAMES.index(key)
                act[va,col]=choose(s[va],pred,alpha)
                unit[va,col]=choose(s[va],pred,1.)
            records.append(dict(fold=j,pair=first+second,alpha=alpha,
                                mean_inner_gain=diag['pooled_gain'],probes=diag['candidates']))
    check((act>=0).all() and (unit>=0).all(),'missing decisions')
    write(out/'selection.csv',records)
    write(out/'gradients.csv',diagnostics)
    write(out/'interaction.csv',[interaction(data,act,'shared'),interaction(data,unit,'unit')])
    evaluate(out,data,NAMES,PAIRS,act)
    fixed=out/'unit'
    fixed.mkdir(exist_ok=True)
    evaluate(fixed,data,NAMES,PAIRS,unit)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    run(load_dev(args.input),args.out)
