"""Only fit a centered ridge correction to the immutable public S4-FIFO predictor."""
import argparse
import csv
import json
import math
from pathlib import Path
import train as t
import residual as r
import sequence as seq
import numpy as np

ROOT = t.BASE
PRIOR = ROOT/'sequence'/'holdout'
OUT = ROOT/'published_residual'
PLAN = t.HERE/'PUBLISHED_RESIDUAL.md'
NAMES = ('published', 'published_residual')


def table(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(path.read_text())


def code():
    return {p.name:t.digest(p) for p in [Path(__file__), PLAN, Path(t.__file__),
                                        Path(r.__file__), Path(seq.__file__)]}


def standardize(x):
    sd = x.std(0)
    return dict(mu=x.mean(0), sd=np.where(sd < 1e-12, 1., sd))


def targets(c, L):
    # The release stores selected actions in rows and true classes in columns.
    y = c.argmin(1)
    return r.center(c - L[:, y].T)


def fit(out):
    t.ensure(not (out/'lock.json').exists(), 'already frozen, use score or a new --out')
    out.mkdir(exist_ok=True, parents=True)
    release = t.check_artifacts()
    info = read(ROOT/'assembled.json')
    dev = ROOT/'development.csv'
    t.ensure(t.digest(dev) == info['files'][dev.name], 'development file changed')
    rows, x = t.load(dev, {'train', 'val'}, with_costs=True)
    old = read(ROOT/'sequence'/'01_residual'/'lock.json')
    t.ensure(t.fingerprint(rows) == old['development'], 'different development data')
    t.ensure(all(code()[k] == old['code'][k] for k in ('train.py','residual.py','sequence.py')),
             'changed methods')
    tr = np.array([row['split']=='train' for row in rows])
    va = ~tr
    t.ensure((tr.sum(), va.sum()) == (5916,654), 'wrong development split')
    L = np.load(t.HF/'cost_matrix.npy', allow_pickle=False).astype(float)
    t.ensure(L.shape == (18,18) and np.isfinite(L).all(), 'unexpected public matrix')
    _, pp, c = t.costs(rows)
    pars = standardize(x[tr])
    z, v = t.design(x[tr], pars), t.design(x[va], pars)
    d = targets(c[tr], L)
    valid = [row for row in rows if row['split']=='val']
    print(seq.now(), 'inferring fixed public baseline on validation', flush=True)
    prob, base, parity = t.public_predict(valid, x[va])
    t.ensure(np.allclose(prob@L.T,base,rtol=0,atol=1e-12), 'matrix mismatch')
    t.save(out/'validation_parity.csv', parity)
    trials = []
    for lam in sorted(t.GRID['direct_ridge'], reverse=True):
        corrected = base + v@r.ridge(z,d,lam)
        s = seq.paired(pp[va],base.argmin(1),corrected.argmin(1),*NAMES,(base,corrected),c[va])
        trials.append(dict(lambda_val=lam, **s))
    best = min(trials,key=lambda row:row['second_pp'])
    for row in trials:
        row['selected'] = int(row is best)
    t.save(out/'tuning.csv',trials)
    lam = best['lambda_val']
    print(seq.now(),'selected regularization',lam,'validation',best['first_pp'],best['second_pp'])
    pars = standardize(x)
    d = targets(c,L)
    w = r.ridge(t.design(x,pars), d, lam)
    t.ensure(np.isfinite(w).all() and np.allclose(w[-1],d.mean(0),atol=1e-11,rtol=0),
             'intercept should be mean centered residual')
    t.ensure(np.max(abs(w.sum(1))) < 1e-9, 'corrections not centered')
    np.savez(out/'locked.npz', **pars, correction=w)
    t.save(out/'intercept.csv',[dict(action=k,offset=w[-1,k]) for k in range(t.K)])
    files = ('tuning.csv','validation_parity.csv','locked.npz','intercept.csv')
    seq.note(out/'lock.json', dict(start_data=info['files']['development.csv'],dev=t.fingerprint(rows),
             selected_lambda=lam, train_traces=2958,validation_traces=327,refit_traces=3285,
             release=release, code=code(), frozen=seq.now(), retrain_trees=False, refit_matrix=False,
             target='center(C - L[:,Y].T)', seed=t.SEED,bootstrap=t.NBOOT,
             files={f:t.digest(out/f) for f in files}))
    print(seq.now(), 'locked only a ridge correction')


def locked(out):
    lock = read(out/'lock.json')
    t.ensure(lock['code']==code() and lock['release']==t.check_artifacts(), 'files changed')
    seq.checked(out,lock['files'])
    return lock


def report(out, rows, base, shift, offset):
    m, pp, c = t.costs(rows)
    i = np.arange(len(rows))
    n = np.array([int(z['requests']) for z in rows])
    sources = np.array([z['source'] for z in rows])
    new = base+shift
    a,b = base.argmin(1),new.argmin(1)
    before,after = pp[i,a],pp[i,b]
    gain = 100.*(m[i,a]-m[i,b])/n
    errors = [((r.center(v)-r.center(c))**2).mean(1) for v in (base,new)]
    gap = base[i,b]-base[i,a]
    advantage = shift[i,a]-shift[i,b]
    bias = offset[a]-offset[b]
    t.ensure(np.all(gap >= 0) and np.all(advantage >= gap-1e-12), 'switch margin violation')
    details = []
    for j,row in enumerate(rows):
        details.append(dict(**{k:row[k] for k in r.KEYS}, requests=n[j], original=a[j],corrected=b[j],
              misses_before=m[j,a[j]],misses_after=m[j,b[j]],best_misses=m[j].min(),
              before_pp=before[j],after_pp=after[j],gain_pp=gain[j],
              original_risk_gap=gap[j],correction_advantage=advantage[j],
              intercept_part=bias[j],feature_part=advantage[j]-bias[j],
              centered_mse_before=errors[0][j],centered_mse_after=errors[1][j]))
    t.save(out/'decisions.csv', details)
    changes = sorted((v for v in details if v['original']!=v['corrected']),key=lambda row:row['gain_pp'])
    if changes:
        t.save(out/'switches.csv', changes)
    stats = []
    for source, ratio, u in t.scopes(rows):
        per = 2 if ratio=='both' else 1
        src = sources[u][::per]
        v = gain[u].reshape(-1,per).mean(1)
        macro = source=='macro'
        est,lo,hi = t.interval(v[:,None],src,macro)
        groups = [u[sources[u]==s] for s in sorted(set(src))] if macro else [u]
        def avg(vec):
            return float(np.mean([vec[g].mean() for g in groups]))
        t.ensure(abs(avg(before)-avg(after)-est[0]) < 1e-11, 'paired gain mismatch')
        stats.append(dict(source=source,ratio=ratio,traces=len(src),contexts=len(u),
            before_pp=avg(before),after_pp=avg(after),gain_pp=est[0],lo=lo[0],hi=hi[0],
            trace_wins=(v>0).sum(),trace_ties=(v==0).sum(),trace_losses=(v<0).sum(),
            switches=(a[u]!=b[u]).sum(),beneficial=(gain[u]>0).sum(),harmful=(gain[u]<0).sum(),
            saved_pp=avg(np.maximum(gain,0)),lost_pp=avg(np.maximum(-gain,0)),
            optimal_before=(before[u]==0).sum(),optimal_after=(after[u]==0).sum(),
            worst_before=before[u].max(),worst_after=after[u].max(),
            mse_down=(errors[1][u]<errors[0][u]).sum(),
            mse_down_harmful=((errors[1][u]<errors[0][u]) & (gain[u]<0)).sum(),
            centered_mse_before=avg(errors[0]),centered_mse_after=avg(errors[1])))
    t.save(out/'summary.csv', stats)
    print(seq.now(),'test results',stats[0],flush=True)


def score(out):
    lock = locked(out)
    t.ensure(not (out/'predicted.json').exists(), 'predictions already made, use audit or a new --out')
    previous = read(PRIOR/'score_manifest.json')
    data = ROOT/'dataset.csv'
    t.ensure(previous['dataset']==t.digest(data) and previous['release']==lock['release'],
             'previous dataset or release changed')
    seq.checked(PRIOR, {k:previous['files'][k] for k in ('choices.csv','scores.npz')})
    dev,_ = t.load(data,{'train','val'},with_costs=True)
    test,x = t.load(data,{'test'},with_costs=False)
    t.ensure(t.fingerprint(dev)==lock['dev'] and len(test)==1646, 'different split')
    t.ensure({r['trace'] for r in dev}.isdisjoint(z['trace'] for z in test),'overlap')
    print(seq.now(), 'inferring public baseline on test features',flush=True)
    p,base,parity = t.public_predict(test,x)
    saved = table(PRIOR/'choices.csv')
    t.ensure(len(saved)==len(test) and all(all(s[k]==q[k] for k in r.KEYS)
             for s,q in zip(test,saved)), 'changed test row order')
    with np.load(PRIOR/'scores.npz') as prior:
        t.ensure(np.allclose(prior['published'],base,atol=1e-12,rtol=0)
                 and np.allclose(prior['published_prob'],p,atol=1e-12,rtol=0),'public score drift')
    with np.load(out/'locked.npz') as w:
        shift = t.design(x,w)@w['correction']
        offset = w['correction'][-1]
    t.ensure(np.isfinite(shift).all(), 'nonfinite prediction')
    a,b = base.argmin(1),(base+shift).argmin(1)
    t.ensure(np.array_equal(a,[int(s['published']) for s in saved]),'baseline decision drift')
    t.save(out/'test_parity.csv',parity)
    np.savez_compressed(out/'scores.npz', published_prob=p,published=base,correction=shift)
    t.save(out/'choices.csv',[dict(**{k:s[k] for k in r.KEYS},published=a[i],published_residual=b[i])
           for i,s in enumerate(test)])
    seq.note(out/'predicted.json', dict(time=seq.now(),prior_manifest=t.digest(PRIOR/'score_manifest.json'),
        lock=t.digest(out/'lock.json'),dataset=previous['dataset'],matched_actions=len(test),
        files={k:t.digest(out/k) for k in ('test_parity.csv','choices.csv','scores.npz')}))
    print(seq.now(), 'both sets of actions written, now opening outcomes',flush=True)
    rows,x2 = t.load(data,{'test'},with_costs=True)
    t.ensure(np.array_equal(x,x2) and all(all(s[k]==q[k] for k in t.META) for s,q in zip(test,rows)),
             'test features changed')
    report(out,rows,base,shift,offset)
    t.ensure(t.digest(data)==previous['dataset'],'changed evaluation file')
    seq.note(out/'scored.json',dict(time=seq.now(),predicted=t.digest(out/'predicted.json'),
          files={k:t.digest(out/k) for k in ('decisions.csv','summary.csv','switches.csv') if (out/k).is_file()}))


def audit(out):
    lock = locked(out)
    pred,scored = read(out/'predicted.json'),read(out/'scored.json')
    seq.checked(out,pred['files'])
    seq.checked(out,scored['files'])
    t.ensure(lock['frozen']<=pred['time']<=scored['time'] and pred['lock']==t.digest(out/'lock.json')
             and scored['predicted']==t.digest(out/'predicted.json')
             and pred['prior_manifest']==t.digest(PRIOR/'score_manifest.json'), 'broken audit chain')
    picked, ledger = table(out/'choices.csv'), table(out/'decisions.csv')
    split = {z['trace']:z['source'] for z in table(ROOT/'final_split.csv') if z['split']=='test'}
    keys = {(s,q) for s in split for q in t.RATIOS}
    t.ensure(len(picked)==len(ledger)==len(keys)==1646 and keys=={(z['trace'],z['ratio']) for z in picked},
             'incomplete predictions')
    raw = {k:read(ROOT/'status'/(k+'.json')) for k in split}
    pair = {}
    all_before,all_after = [],[]
    for z,row in zip(picked,ledger):
        name,q = z['trace'],z['ratio']
        trace = raw[name]
        t.ensure(all(z[k]==row[k] for k in r.KEYS) and split[name]==trace['source']==z['source']
                 and trace['eligible'] and trace['trace']==name, 'invalid ledger row')
        m = next(c['m'] for c in trace['contexts'] if c['ratio']==q)
        a,b = [int(z[k]) for k in NAMES]
        n = trace['requests']
        actual = [int(row[k]) for k in ('requests','original','corrected','misses_before','misses_after','best_misses')]
        t.ensure(actual==[n,a,b,m[a],m[b],min(m)], 'raw replay mismatch')
        u,v,g = [100*y/n for y in (m[a]-min(m),m[b]-min(m),m[a]-m[b])]
        t.ensure(all(abs(float(row[k])-y)<1e-11 for k,y in zip(('before_pp','after_pp','gain_pp'),(u,v,g))),
                 'decision regret mismatch')
        all_before.append(u)
        all_after.append(v)
        pair.setdefault(name,[]).append(g)
    gains = [math.fsum(x)/2 for x in pair.values()]
    full = math.fsum(gains)
    summary = table(out/'summary.csv')[0]
    for vector,column in [(all_before,'before_pp'),(all_after,'after_pp'),(gains,'gain_pp')]:
        t.ensure(abs(math.fsum(vector)/len(vector)-float(summary[column]))<1e-11, 'mean mismatch')
    t.ensure(sum(v>0 for v in gains)==int(summary['trace_wins']) and
             sum(v<0 for v in gains)==int(summary['trace_losses']), 'trace counts mismatch')
    audit = dict(paired_traces=len(pair),contexts=len(picked),raw_choices=2*len(picked),
        baseline_matches=pred['matched_actions'],loo_gain_min=(full-max(gains))/(len(pair)-1),
        loo_gain_max=(full-min(gains))/(len(pair)-1),scored=t.digest(out/'scored.json'))
    seq.note(out/'audit.json',audit)
    print('Verified',audit)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('fit','score','audit'))
    parser.add_argument('--out',type=Path,default=OUT)
    args = parser.parse_args()
    {'fit':fit,'score':score,'audit':audit}[args.stage](args.out)

