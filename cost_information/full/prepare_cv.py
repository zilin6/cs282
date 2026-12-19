"""Export development-only inputs. Run next to the existing replay on the research host."""
from pathlib import Path
import hashlib
import json
import train as t
import numpy as np


def key(source, name):
    return hashlib.sha256(f'282/{source}/{name}'.encode()).hexdigest()


def main():
    out = t.BASE/'residual_cv'
    public = json.loads((out/'public_dev.json').read_text())
    expected = json.loads((t.ROOT/'reports/published/lock.json').read_text())
    path = t.BASE/'development.csv'
    cache = out/'public_dev.npz'
    t.ensure(t.digest(path)==public['dev']==expected['start_data'], 'development mismatch')
    t.ensure(t.digest(cache)==public['cache'] and public['release']==expected['release'], 'cache mismatch')
    matrix = t.HF/'cost_matrix.npy'
    t.ensure(t.digest(matrix)==public['release'][str(matrix.relative_to(t.ROOT))], 'matrix mismatch')
    rows,x = t.load(path,{'train','val'},with_costs=True)
    t.ensure(t.fingerprint(rows)==expected['dev'],'not the same development cohort as B2')
    with np.load(cache,allow_pickle=False) as data:
        risk=data['risk']
        for column in ('trace','ratio'):
            np.testing.assert_array_equal(data[column],[z[column] for z in rows])
        L=np.load(matrix,allow_pickle=False)
        np.testing.assert_allclose(data['prob']@L.T,risk,atol=1e-12,rtol=0)
    # Each target is a function of its own replay and a fixed external matrix.
    # Class-conditional means and all feature statistics are computed inside each fold.
    _,pp,c=t.costs(rows)
    target=c-L[:,c.argmin(1)].T
    target-=target.mean(axis=1,keepdims=True)
    ids=[key(z['source'],z['trace'])[:16] for z in rows]
    t.ensure(len(set(ids))==3285,'trace id collision')
    dst=out/'development_inputs.npz'
    np.savez_compressed(dst,trace_id=ids,source=[z['source'] for z in rows],
                        ratio=[z['ratio'] for z in rows],x=x,risk=risk,c=c,d=target,pp=pp)
    print('Private derived input',dst.name,t.digest(dst))


if __name__=='__main__':
    main()
