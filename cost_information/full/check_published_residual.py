"""Verify the public residual fit from the normal equations and rerun no optimizers."""
import csv, json, hashlib
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parents[2]/'results/cost_information/full'
folder=base/'published_residual'
def rows(path):
    with path.open(newline='') as fp:
        return list(csv.DictReader(fp))

def features(data):
    return np.asarray([[float(row['x'+str(i)]) for i in range(73)] for row in data])

train=rows(base/'development.csv')
x=features(train)
w=np.load(folder/'locked.npz')
L=np.load(base.parents[2]/'upstream/hf-s4fifo/cost_matrix.npy')
m=np.array([[int(row['m'+str(i)]) for i in range(18)] for row in train])
n=np.array([int(row['requests']) for row in train])
f=np.array([int(row['fifo_misses']) for row in train])
cost=(m/n[:,None])/(f/n+1e-9)[:,None]
# Centering the full FIFO-normalized misses cancels any common oracle anchor.
d=cost-np.stack([L[:,int(a)] for a in m.argmin(1)])
d-=d.mean(1,keepdims=True)
mu=x.mean(0)
sd=x.std(0)
sd[sd<1e-12]=1
np.testing.assert_allclose(w['mu'],mu,atol=1e-10)
np.testing.assert_allclose(w['sd'],sd,atol=1e-10)
z=(x-mu)/sd
lam=float(min(rows(folder/'tuning.csv'),key=lambda v:float(v['second_pp']))['lambda_val'])
assert lam==json.loads((folder/'lock.json').read_text())['selected_lambda']
coef=w['correction']
e=z@coef[:-1]+coef[-1]-d
err=max(abs(e.mean(0)).max(), abs(z.T@e/len(x)+lam*coef[:-1]).max())
assert err<1e-9,err
lookup={(row['trace'],row['ratio']):row for row in rows(base/'dataset.csv') if row['split']=='test'}
choices=rows(folder/'choices.csv')
v=features([lookup[row['trace'],row['ratio']] for row in choices])
old=np.load(base/'sequence/holdout/scores.npz')
scores=np.load(folder/'scores.npz')
baseline=(L@old['published_prob'].T).T
correction=((v-w['mu'])/w['sd'])@coef[:-1]+coef[-1]
np.testing.assert_allclose(correction,scores['correction'],atol=1e-12)
np.testing.assert_allclose(baseline,scores['published'],atol=1e-12)
assert np.array_equal(baseline.argmin(1),[int(v['published']) for v in choices])
assert np.array_equal((baseline+correction).argmin(1),[int(v['published_residual']) for v in choices])
details=rows(folder/'decisions.csv')
g=np.array([100*(int(v['misses_before'])-int(v['misses_after']))/int(v['requests']) for v in details])
g=g.reshape(-1,2).mean(1)
rng=np.random.default_rng(282)
lo,hi=np.quantile(g[rng.integers(len(g),size=(10000,len(g)))].mean(1),[.025,.975])
summary=rows(folder/'summary.csv')[0]
np.testing.assert_allclose([float(summary[k]) for k in ('gain_pp','lo','hi')],[g.mean(),lo,hi],atol=1e-12)
audit=dict(dev_rows=len(x),max_stationarity_error=float(err),test_contexts=len(v),seed=282,
          bootstraps=10000,mean_gain_pp=float(g.mean()),lo=float(lo),hi=float(hi),
          fit=hashlib.sha256((folder/'locked.npz').read_bytes()).hexdigest())
print(audit)
(folder/'normal_equations.json').write_text(json.dumps(audit,indent=2)+'\n')

