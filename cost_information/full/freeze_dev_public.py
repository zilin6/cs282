"""Compute the frozen public scores on development features. Never read test data."""
from pathlib import Path
import json
import train as t
import numpy as np


def main():
    dev=t.BASE/'development.csv'
    out=t.BASE/'residual_cv'
    out.mkdir(exist_ok=True)
    cached=out/'public_dev.npz'
    t.ensure(not cached.exists(), 'public cache exists')
    prior=json.loads((t.BASE/'published_residual'/'lock.json').read_text())
    t.ensure(t.digest(dev)==prior['start_data'] and t.check_artifacts()==prior['release'],
             'different public release or development sample')
    rows,x=t.load(dev,{'train','val'},with_costs=False)
    t.ensure(len(rows)==6570 and len({r['trace'] for r in rows})==3285,'development size')
    print('Public predictor, 6570 development features, no outcomes',flush=True)
    p,risk,parity=t.public_predict(rows,x)
    L=np.load(t.HF/'cost_matrix.npy',allow_pickle=False)
    np.testing.assert_allclose(p@L.T,risk,rtol=0,atol=1e-12)
    np.savez_compressed(cached, trace=[r['trace'] for r in rows],
            ratio=[r['ratio'] for r in rows], prob=p, risk=risk)
    t.dump(out/'public_dev.json',dict(dev=t.digest(dev),release=prior['release'],
           cache=t.digest(cached),script=t.digest(Path(__file__)),rows=len(rows),
           max_prob_error=float(max(r['max_prob_error'] for r in parity)),
           max_risk_error=float(max(r['max_risk_error'] for r in parity))))
    print('Verified',len(rows),'development predictions')
if __name__=='__main__':
    main()
