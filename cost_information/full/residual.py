"""Frozen linear-residual correction and a same-lambda ridge supervision control.

Run fit after train.py --train-only, and score after train.py --score-only.
MSE compares FIFO-normalized risks with their per-context action mean removed.
MSE diagnostics and changes are per context. W/T/L and bootstrap units are traces.
"""
import argparse
import csv
import json
from pathlib import Path

import train as t
import numpy as np

OUT = t.BASE / 'residual'
MAIN = t.BASE / 'fit'
PAIRS = {
    'residual': ('linear', 'linear_residual'),
    'ridge_information': ('class_ridge', 'direct_ridge'),
    'residual_vs_public': ('published', 'linear_residual'),
}
NAMES = ('linear', 'linear_residual', 'class_ridge', 'direct_ridge', 'published')
KEYS = ('trace', 'source', 'ratio')


def center(x):
    return x - x.mean(axis=1, keepdims=True)


def ridge(z, target, lam):
    return t.fit_linear('direct_ridge', z, target, None, lam)


def linear_risk(z, pars):
    p = t.expand(t.softmax(z @ pars['linear'], axis=1), pars['seen'])
    return p @ pars['matrix']


def targets(c, pars):
    compressed = pars['matrix'][c.argmin(1)]
    return compressed, c - compressed


def tune(rows, x, linear_lambda):
    """The validation split enters only the decision loss for each candidate."""
    _, pp, c = t.costs(rows)
    tr = np.array([r['split'] == 'train' for r in rows])
    va = np.array([r['split'] == 'val' for r in rows])
    t.ensure((tr | va).all() and tr.any() and va.any(), 'expected train and val only')
    pars = t.training_info(x[tr], c[tr])
    z, v = t.design(x[tr], pars), t.design(x[va], pars)
    pars['linear'] = t.fit_linear('linear', z, c[tr], pars['seen'], linear_lambda)
    base = linear_risk(v, pars)
    _, d = targets(c[tr], pars)
    results = []
    for lam in sorted(t.GRID['direct_ridge'], reverse=True):
        t.ensure(0 < lam < np.inf, 'only finite positive correction lambdas allowed')
        correction = v @ ridge(z, center(d), lam)
        a = (base + correction).argmin(1)
        val = float(pp[va][np.arange(len(a)), a].mean())
        results.append(dict(lambda_val=lam, mean_val_pp=val))
    selected = min(results, key=lambda r: r['mean_val_pp'])['lambda_val']
    for r in results:
        r['selected'] = int(r['lambda_val'] == selected)
    return selected, results


def identity_error(full, compressed, delta):
    """Check H(C) = H(M[Y]) + H(C - M[Y]) before any per-action argmin."""
    err = float(np.max(np.abs(full - (compressed + delta))))
    scale = max(1., *(float(np.max(np.abs(a))) for a in (full, compressed, delta)))
    t.ensure(np.isfinite(err) and err <= 1e-9 * scale, 'ridge additivity failed')
    return err


def verify_files(root, hashes, filenames):
    for name in filenames:
        t.ensure(hashes.get(name) == t.digest(root / name), 'changed file: ' + str(root / name))


def main_bundle(main, dev):
    lock = json.loads((main / 'lock.json').read_text())
    t.ensure(lock['script_sha256'] == t.digest(Path(t.__file__)), 'train.py changed')
    t.ensure(not lock['retrain_trees'], 'expected the frozen public baseline')
    t.ensure(lock['dev_sha256'] == t.fingerprint(dev), 'main development data changed')
    verify_files(main, lock['fit_files'], ('locked.npz', 'tuning.csv'))
    with np.load(main / 'locked.npz') as bundle:
        pars = {k: bundle[k] for k in ('mu', 'sd', 'seen', 'matrix', 'linear', 'direct_ridge')}
    return lock, pars


def fit(dev=t.BASE / 'development.csv', out=OUT, main=MAIN):
    t.ensure(not (out / 'lock.json').exists(), 'residual fit already frozen')
    rows, x = t.load(dev, {'train', 'val'}, with_costs=True)
    base, pars = main_bundle(main, rows)
    linear_lambda = base['selected']['linear']
    direct_lambda = base['selected']['direct_ridge']
    lam, tuning = tune(rows, x, linear_lambda)
    _, _, c = t.costs(rows)
    z = t.design(x, pars)
    bm, d = targets(c, pars)
    # The correction for pM and the delta in the identity have different roles.
    # Only the former is centered and tuned against actual decisions of pM.
    correction = ridge(z, center(d), lam)
    compressed = ridge(z, bm, direct_lambda)
    delta = ridge(z, d, direct_lambda)
    err = identity_error(pars['direct_ridge'], compressed, delta)
    t.ensure(np.isfinite(correction).all(), 'nonfinite correction')
    out.mkdir(parents=True, exist_ok=True)
    t.save(out / 'tuning.csv', tuning)
    np.savez(out / 'locked.npz', correction=correction, class_ridge=compressed,
             same_lambda_delta=delta)
    lock = dict(script_sha256=t.digest(Path(__file__)), train_sha256=base['script_sha256'],
                main_lock_sha256=t.digest(main / 'lock.json'), dev_sha256=base['dev_sha256'],
                train_traces=base['train_traces'], val_traces=base['val_traces'],
                selected=dict(linear=linear_lambda, linear_residual=lam,
                              class_ridge=direct_lambda, direct_ridge=direct_lambda),
                max_coefficient_identity_error=err, bootstrap=t.NBOOT, seed=t.SEED,
                fit_files={k: t.digest(out / k) for k in ('locked.npz', 'tuning.csv')})
    t.dump(out / 'lock.json', lock)
    print('Frozen residual fit', lock['selected'], 'ridge identity error', err, flush=True)


def predictions(rows, x, out, main, pars, main_score):
    """Only use score arrays and the decision ledger from the main model."""
    verify_files(main, main_score['files'], ('choices.csv', 'scores.npz'))
    with (main / 'choices.csv').open(newline='') as f:
        saved = list(csv.DictReader(f))
    t.ensure(len(saved) == len(rows) and all(
        all(r[k] == s[k] for k in KEYS) for r, s in zip(rows, saved)), 'main test order changed')
    z = t.design(x, pars)
    base = linear_risk(z, pars)
    direct = z @ pars['direct_ridge']
    with np.load(out / 'locked.npz') as w:
        corrected = base + z @ w['correction']
        compressed = z @ w['class_ridge']
        err = identity_error(direct, compressed, z @ w['same_lambda_delta'])
    with np.load(main / 'scores.npz') as scores:
        published = scores['published_risk']
        for a, key in [(base, 'linear_risk'), (direct, 'direct_ridge_scores')]:
            t.ensure(a.shape == scores[key].shape and
                     np.allclose(a, scores[key], atol=1e-12, rtol=1e-10), 'main score mismatch: ' + key)
    risk = dict(linear=base, linear_residual=corrected, class_ridge=compressed,
                direct_ridge=direct, published=published)
    t.ensure(all(a.shape == (len(rows), t.K) and np.isfinite(a).all()
                 for a in risk.values()), 'invalid risk matrix')
    acts = {k: a.argmin(1) for k, a in risk.items()}
    for name in ('linear', 'direct_ridge', 'published'):
        t.ensure(np.array_equal(acts[name], [int(r[name]) for r in saved]),
                 'main decision mismatch: ' + name)
    np.savez(out / 'scores.npz', **risk)
    t.save(out / 'choices.csv', [
        {**{k: r[k] for k in KEYS}, **{k: a[i] for k, a in acts.items()}}
        for i, r in enumerate(rows)])
    return risk, acts, err


def report(rows, risk, acts, out, nboot=t.NBOOT):
    m, pp, c = t.costs(rows)
    ii = np.arange(len(rows))
    n = np.array([int(r['requests']) for r in rows])
    source = np.array([r['source'] for r in rows])
    meta = [{k: r[k] for k in (*KEYS, 'requests')} for r in rows]
    mse, regret, normalized = {}, {}, {}
    decisions, differences = [], []
    for name in NAMES:
        a = acts[name]
        mse[name] = np.mean((center(risk[name]) - center(c)) ** 2, axis=1)
        regret[name], normalized[name] = pp[ii, a], c[ii, a]
        for i in ii:
            decisions.append(dict(**meta[i], model=name, action=a[i], misses=m[i, a[i]],
                                  oracle_misses=m[i].min(), regret_pp=regret[name][i],
                                  regret_fifo=normalized[name][i], centered_mse=mse[name][i]))
    gains, mse_gains = [], []
    for label, (k, h) in PAIRS.items():
        a, b = acts[k], acts[h]
        dm = m[ii, a] - m[ii, b]
        gain, mse_gain = 100. * dm / n, mse[k] - mse[h]
        gains.append(gain)
        mse_gains.append(mse_gain)
        for i in ii:
            differences.append(dict(**meta[i], contrast=label, baseline=k, alternative=h,
                                    initial=a[i], new_action=b[i], saved_misses=dm[i],
                                    gain_pp=gain[i], centered_mse_gain=mse_gain[i],
                                    mse_down_harmful=int(mse_gain[i] > 0 and dm[i] < 0)))
    values = np.column_stack(gains + mse_gains)
    summary, contrasts = [], []
    for s, ratio, u in t.scopes(rows):
        per = 2 if ratio == 'both' else 1
        src = source[u][::per]
        paired = values[u].reshape(len(src), per, -1).mean(axis=1)
        est, lo, hi = t.interval(paired, src, s == 'macro', nboot)
        scope = s if ratio == 'both' else (ratio if s == 'all' else s + '/' + ratio)
        hdr = dict(scope=scope, source=s, ratio=ratio, traces=len(src), contexts=len(u))
        groups = [u[source[u] == key] for key in sorted(set(src))] if s == 'macro' else [u]

        def avg(v):
            return np.mean([v[g].mean() for g in groups])

        for name in NAMES:
            summary.append(dict(**hdr, model=name, mean_pp=avg(regret[name]),
                                mean_fifo=avg(normalized[name]), centered_mse=avg(mse[name]),
                                optimal=int((regret[name][u] == 0).sum()), worst_pp=regret[name][u].max()))
        for j, (label, (k, h)) in enumerate(PAIRS.items()):
            b = j + len(PAIRS)
            by_trace = paired[:, j]
            v, mg = values[u, j], values[u, b]
            t.ensure(np.isclose(est[j], avg(regret[k]) - avg(regret[h]), atol=1e-10, rtol=1e-10),
                     'paired gain mismatch')
            contrasts.append(dict(**hdr, contrast=label, baseline=k, alternative=h,
                gain_pp=est[j], lo=lo[j], hi=hi[j], centered_mse_gain=est[b], mse_lo=lo[b], mse_hi=hi[b],
                wins=int((by_trace > 0).sum()), ties=int((by_trace == 0).sum()),
                losses=int((by_trace < 0).sum()), changes=int((acts[k][u] != acts[h][u]).sum()),
                beneficial=int((v > 0).sum()), harmful=int((v < 0).sum()),
                mse_down=int((mg > 0).sum()), mse_up=int((mg < 0).sum()),
                mse_down_harmful=int(((mg > 0) & (v < 0)).sum()),
                mse_down_beneficial=int(((mg > 0) & (v > 0)).sum()),
                mse_up_beneficial=int(((mg < 0) & (v > 0)).sum())))
    for name, records in [('summary', summary), ('contrasts', contrasts),
                          ('decisions', decisions), ('differences', differences)]:
        t.save(out / (name + '.csv'), records)
    for r in contrasts:
        if r['scope'] in ('all', 'macro'):
            print(r['scope'], r['contrast'], *(round(r[k], 6) for k in ('gain_pp', 'lo', 'hi')),
                  'mse_down_harmful', r['mse_down_harmful'], flush=True)


def score(data=t.BASE / 'dataset.csv', out=OUT, main=MAIN):
    t.ensure(not (out / 'score_manifest.json').exists(), 'residual score already complete')
    lock = json.loads((out / 'lock.json').read_text())
    t.ensure(lock['script_sha256'] == t.digest(Path(__file__)) and
             lock['train_sha256'] == t.digest(Path(t.__file__)), 'changed score code')
    t.ensure(lock['main_lock_sha256'] == t.digest(main / 'lock.json'), 'main lock changed')
    verify_files(out, lock['fit_files'], ('locked.npz', 'tuning.csv'))
    main_manifest = main / 'score_manifest.json'
    main_score = json.loads(main_manifest.read_text())
    t.ensure(main_score['lock_sha256'] == lock['main_lock_sha256'], 'wrong main score lock')
    dev, _ = t.load(data, {'train', 'val'}, with_costs=True)
    base, pars = main_bundle(main, dev)
    t.ensure(lock['dev_sha256'] == base['dev_sha256'], 'different development set')
    test, x = t.load(data, {'test'}, with_costs=False)
    t.ensure({r['trace'] for r in dev}.isdisjoint(r['trace'] for r in test), 'split overlap')
    risk, acts, err = predictions(test, x, out, main, pars, main_score)
    # Outcomes enter only after writing this experiment's own choices.
    checksum = t.digest(data)
    t.ensure(main_score['dataset_sha256'] == checksum, 'different main evaluation data')
    outcomes, x2 = t.load(data, {'test'}, with_costs=True)
    t.ensure(np.array_equal(x, x2) and all(all(a[k] == b[k] for k in t.META)
             for a, b in zip(test, outcomes)), 'test metadata/features changed')
    report(outcomes, risk, acts, out)
    files = ('choices.csv', 'scores.npz', 'summary.csv', 'contrasts.csv', 'decisions.csv', 'differences.csv')
    t.ensure(t.digest(data) == checksum, 'dataset changed during score')
    t.dump(out / 'score_manifest.json', dict(dataset_sha256=checksum, lock_sha256=t.digest(out / 'lock.json'),
        main_score_sha256=t.digest(main_manifest), traces=len(test) // 2,
        max_prediction_identity_error=err, files={name: t.digest(out / name) for name in files}))


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('fit', 'score'))
    p.add_argument('--dataset', type=Path, help='default: development.csv for fit, dataset.csv for score')
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--main', type=Path, default=MAIN)
    a = p.parse_args()
    if a.stage == 'fit':
        fit(a.dataset or t.BASE / 'development.csv', a.out, a.main)
    else:
        score(a.dataset or t.BASE / 'dataset.csv', a.out, a.main)


if __name__ == '__main__':
    run()
