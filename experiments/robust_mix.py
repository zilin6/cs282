"""B17. Maximize the lesser validation gain under trace and source weighting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from capacity import read
from residual_cv import ROOT, check, write
from shrinkage import worker
from strength import candidates, choose, evaluate, load_dev

MODELS = 'AVWHTSRP'
PAIRS = 'AR TR SR HR RP AP AV AW AH AT AS TS'.split()
TOL = 1e-14


def criterion(scores, source, pp, v, w):
    """Compute the gains at every hard-decision interval and its boundaries."""
    start, direction = scores+v, w-v
    first = start.argmin(1)
    active = np.flatnonzero(first != (start+direction).argmin(1))
    beta = candidates(start[active], direction[active])
    rows = np.arange(len(pp))
    improvement = pp[rows, scores.argmin(1)]-pp[rows, first]
    _, index, size = np.unique(source, return_counts=True, return_inverse=True)
    # Two capacities per trace. Each source receives total mass 1/number of sources.
    weights = np.column_stack([np.full(len(pp), 1./len(pp)), 1./(len(size)*size[index])])
    np.testing.assert_allclose(weights.sum(0), 1., atol=1e-12, rtol=1e-12)
    benefit = np.tile(improvement@weights, (len(beta), 1))
    for k in range(0, len(beta), 32):
        a = beta[k:k+32]
        winner = (start[active]+a[:, None, None]*direction[active]).argmin(axis=2)
        delta = pp[active, first[active]]-pp[active[None, :], winner]
        benefit[k:k+len(a)] += delta@weights[active]
    objective = np.column_stack((benefit, benefit.min(1)))
    selected = {m: int(np.flatnonzero(x >= x.max()-TOL)[0]) for m, x in zip('TSR', objective.T)}
    return beta, objective, selected


def distribution_gains(src, values):
    names = sorted(set(src))
    pooled = float(values.mean())
    equal = float(np.mean([values[src == g].mean() for g in names]))
    return dict(trace_gain=pooled, source_gain=equal, worst=min(pooled, equal))


def report(data, out, a):
    src = data['source']
    pp = np.take_along_axis(data['pp'], a, axis=1)
    records, deletion = [], []
    for j, model in enumerate(MODELS):
        d = pp[:, 0]-pp[:, j]
        records.append(dict(model=model, **distribution_gains(src, d), severe=(d <= -1).sum(),
                            changed=(a[:, 0] != a[:, j]).sum()))
        for omitted in sorted(set(src)):
            mask = src != omitted
            deletion.append(dict(model=model, removed=omitted, **distribution_gains(src[mask], d[mask])))
    write(out/'weighting.csv', records)
    write(out/'sensitivity.csv', deletion)


def run(path, mat, out, jobs):
    check(not out.exists() or not any(out.iterdir()), 'use empty output directory')
    data = load_dev(path)
    s, src = data['risk'], data['source']
    groups = sorted(set(src))
    check(len(groups) == 10, 'wrong cohort')
    spec = [(path, mat, omit) for k in (1, 2) for omit in combinations(groups, k)]
    fits = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for omit, pred, _ in pool.map(worker, spec):
            fits[omit] = pred
    old = {r['held_source']: float(r['beta_T']) for r in read(ROOT/'reports/shrinkage/selection.csv')}
    result = np.full((len(s), len(MODELS)), -1, dtype=int)
    result[:, 0] = s.argmin(1)
    rows, curves = [], []
    for g in groups:
        tr = src != g
        va = ~tr
        h = np.full((tr.sum(), 2, 18), np.nan)
        for k in groups:
            if k != g:
                h[src[tr] == k] = fits[tuple(sorted((g, k)))][k]
        check(np.isfinite(h).all(), 'missing inner predictions')
        betas, gains, ids = criterion(s[tr], src[tr], data['pp'][tr], h[:, 0], h[:, 1])
        mix = dict(V=0., W=1., H=.5, **{m: betas[i] for m, i in ids.items()})
        np.testing.assert_allclose(mix['T'], old[g], atol=1e-12, rtol=0.)
        fallback = gains[ids['R'], 2] <= 0.
        pred = fits[g,][g]
        for model, b in mix.items():
            result[va, MODELS.index(model)] = choose(s[va]+pred[:, 0], pred[:, 1]-pred[:, 0], b)
        result[va, -1] = result[va, 0 if fallback else MODELS.index('R')]
        rows.append(dict(held_source=g, candidates=len(betas), fallback=int(fallback),
                         **{'beta_'+m: mix[m] for m in 'TSR'},
                         **{m+'_'+key: gains[i, j] for m, i in ids.items()
                            for j, key in enumerate(('trace_gain', 'source_gain', 'worst'))}))
        curves.extend(dict(held_source=g, order=i, beta=b, trace_gain=r[0], source_gain=r[1],
                           worst=r[2]) for i, (b, r) in enumerate(zip(betas, gains)))
    check((result >= 0).all(), 'unfilled outer prediction')
    ref = read(ROOT/'reports/shrinkage/oof.csv')
    for k in ('trace_id', 'source', 'ratio'):
        np.testing.assert_array_equal(data[k], [r[k] for r in ref])
    for m in 'AVWHT':
        np.testing.assert_array_equal(result[:, MODELS.index(m)], [int(r[m+'_action']) for r in ref])
    out.mkdir(parents=True, exist_ok=True)
    write(out/'selection.csv', rows)
    write(out/'curves.csv', curves)
    evaluate(out, data, MODELS, PAIRS, result)
    for name in ('summary.csv', 'contrasts.csv'):
        write(out/name, [r for r in read(out/name) if not r['scope'].startswith('fold_')])
    report(data, out, result)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--matrix', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--jobs', type=int, default=22)
    args = cli.parse_args()
    run(args.input, args.matrix, args.out, args.jobs)
