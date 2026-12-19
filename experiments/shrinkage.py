"""B15. Interpolate calibrated risks with fully nested leave-source-out ERM."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from capacity import read
from direction import transform, softmin, temperature
from local_ridge import solve, calibrate
from matrix_control import matrix
from residual_cv import ROOT, check, write
from strength import choose, evaluate, load_dev, search

MODELS = 'AVWHTD'
PAIRS = 'VH WH DT VT WT HT AV AW AH AT AD VW'.split()
CBS = 'Tencent CBS'


def fit(data, mat, omit):
    src = data['source']
    held = np.isin(src, omit)
    tr = ~held
    check(held.any() and tr.any() and (tr[::2] == tr[1::2]).all(), 'unpaired source')
    check(set(src[tr]).isdisjoint(omit), 'source leak')
    z, v = transform(data['x'][tr], data['x'][held])
    s, c = data['risk'][tr], data['c'][tr]
    tau = temperature(s)
    q = softmin(s, tau)
    predictions, stats = [], []
    for model, t in [('V', mat[:, c.argmin(1)].T), ('W', c)]:
        w, _, info = solve(z, t-s, q, 'W')
        coef, raw = calibrate(z, w, tau)
        predictions.append(v@coef)
        stats.append(dict(omit_1=omit[0], omit_2='' if len(omit)==1 else omit[1],
                          train_traces=tr.sum()//2, train_sources=len(set(src[tr])),
                          model=model, tau=tau, raw_rms=raw, **info))
    pred = np.stack(predictions, axis=1)
    return {name: pred[src[held] == name] for name in omit}, stats


def worker(job):
    path, mat_path, omit = job
    return omit, *fit(load_dev(path), matrix(mat_path), omit)


def select(s, h, c, pp):
    """Compute every inner validation risk, including both single-endpoint policies."""
    start, change = s+h[:, 0], h[:, 1]-h[:, 0]
    def risk(beta):
        return pp[np.arange(len(s)), choose(start, change, beta)].mean()
    params, stats = search(start, change, c, pp)
    beta = dict(V=0., W=1., H=.5, T=params['P'])
    beta['D'] = float(risk(1.) < risk(0.)-1e-14)
    losses = {m: risk(v) for m, v in beta.items()}
    check(losses['T'] <= min(losses.values())+1e-12, 'missed optimum')
    return beta, dict(beta_T=beta['T'], beta_D=beta['D'], candidates=stats['candidates'],
                      **{'inner_'+m+'_pp': v for m, v in losses.items()})


def predict(data, fits):
    src, s = data['source'], data['risk']
    groups = sorted(set(src))
    results = np.full((len(s), len(MODELS)), -1, dtype=int)
    results[:, 0] = s.argmin(1)
    decisions = []
    for g in groups:
        va = src == g
        tr = ~va
        pred = np.full((len(s), 2, s.shape[1]), np.nan)
        for k in groups:
            if g != k:
                pred[src == k] = fits[tuple(sorted((g, k)))][k]
        check(np.isnan(pred[va]).all() and np.isfinite(pred[tr]).all(), 'incomplete nested fits')
        beta, stats = select(s[tr], pred[tr], data['c'][tr], data['pp'][tr])
        outer = fits[g,][g]
        for m, b in beta.items():
            results[va, MODELS.index(m)] = choose(s[va]+outer[:, 0], outer[:, 1]-outer[:, 0], b)
        decisions.append(dict(held_source=g, held_traces=va.sum()//2, inner_traces=tr.sum()//2, **stats))
    check((results >= 0).all(), 'incomplete result')
    return results, decisions


def report_transfer(data, a, pairs, models):
    src = data['source']
    pp = np.take_along_axis(data['pp'], a, axis=1)
    val = dict(zip(models, pp.T))
    records = []
    for left, right in pairs:
        g = val[left]-val[right]
        records.append(dict(contrast=left+right, gain_pp=g.mean(),
                       source_equal_pp=np.mean([g[src == k].mean() for k in sorted(set(src))]),
                       without_tencent_cbs_pp=g[src != CBS].mean()))
    return records


def run(path, mat_path, out, jobs):
    data = load_dev(path)
    check(not out.exists() or not any(out.iterdir()), 'use an empty directory')
    names = sorted(set(data['source']))
    check(len(names) == 10, 'unexpected cohort')
    todo = [(path, mat_path, omitted) for k in (1, 2) for omitted in combinations(names, k)]
    fits, records = {}, []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for omit, pred, logs in pool.map(worker, todo):
            fits[omit] = pred
            records.extend(logs)
    a, selection = predict(data, fits)
    reference = read(ROOT/'reports/matrix_control/source/oof.csv')
    for k in ('trace_id', 'ratio', 'source'):
        np.testing.assert_array_equal(data[k], [r[k] for r in reference])
    for j, m in enumerate('AVW'):
        np.testing.assert_array_equal(a[:, j], [int(r[m+'_action']) for r in reference])
    out.mkdir(parents=True, exist_ok=True)
    write(out/'fits.csv', records)
    write(out/'selection.csv', selection)
    evaluate(out, data, MODELS, PAIRS, a)
    for name in ('summary.csv', 'contrasts.csv'):
        write(out/name, [r for r in read(out/name) if not r['scope'].startswith('fold_')])
    write(out/'transfer.csv', report_transfer(data, a, PAIRS, MODELS))
    src = data['source']
    rows = []
    for scope, ids in [('all', np.ones(len(a), bool))] + [('source_'+s, src==s) for s in names]:
        discord = a[:, 1] != a[:, 2]
        for m in 'HTD':
            y = a[:, MODELS.index(m)]
            third = (y != a[:, 1]) & (y != a[:, 2])
            check(not (third & ~discord).any(), 'invalid convex combination')
            rows.append(dict(scope=scope, model=m, contexts=ids.sum(), disagreed=(ids & discord).sum(),
                             chose_V=(ids & discord & (y == a[:, 1])).sum(),
                             chose_W=(ids & discord & (y == a[:, 2])).sum(), third=(ids & third).sum()))
    write(out/'switches.csv', rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--matrix', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--jobs', type=int, default=22)
    args = cli.parse_args()
    run(args.input, args.matrix, args.out, args.jobs)
