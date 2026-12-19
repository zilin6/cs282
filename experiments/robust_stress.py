"""B17 stress test. Repeat both weighting objectives with one extra source removed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from capacity import read
from residual_cv import ROOT, check, interval, write
from robust_mix import MODELS, PAIRS, criterion, distribution_gains
from shrinkage import worker
from strength import choose, load_dev


def inner(data, fits, omit):
    src = data['source']
    tr = ~np.isin(src, omit)
    check(len(set(src[tr])) == 8, 'wrong training sources')
    h = np.full((tr.sum(), 2, 18), np.nan)
    for k in sorted(set(src[tr])):
        h[src[tr] == k] = fits[tuple(sorted((*omit, k)))][k]
    check(np.isfinite(h).all(), 'incomplete nested predictions')
    beta, values, selected = criterion(data['risk'][tr], src[tr], data['pp'][tr], h[:, 0], h[:, 1])
    return dict(train_traces=tr.sum()//2, candidates=len(beta),
                fallback=int(values[selected['R'], 2] <= 0),
                **{'beta_'+m: beta[i] for m, i in selected.items()},
                **{m+'_'+key: values[i, j] for m, i in selected.items()
                   for j, key in enumerate(('trace_gain', 'source_gain', 'worst'))})


def assemble(data, fits, decisions):
    src, s = data['source'], data['risk']
    groups = sorted(set(src))
    a = np.full((len(src), 9, len(MODELS)), -1, dtype=np.int8)
    a[:, :, 0] = s.argmin(1)[:, None]
    selected = []
    for g in groups:
        mask = src == g
        for slot, extra in enumerate(k for k in groups if k != g):
            key = tuple(sorted((g, extra)))
            params = decisions[key]
            held = fits[key][g]
            mix = dict(V=0., W=1., H=.5, **{m: params['beta_'+m] for m in 'TSR'})
            for m, b in mix.items():
                a[mask, slot, MODELS.index(m)] = choose(s[mask]+held[:, 0], held[:, 1]-held[:, 0], b)
            a[mask, slot, -1] = a[mask, slot, 0 if params['fallback'] else MODELS.index('R')]
            selected.append(dict(held_source=g, removed=extra, slot=slot, **params))
    check((a >= 0).all(), 'missing actions')
    return a, selected


def report(data, out, a, selected):
    src = data['source']
    pp = data['pp'][np.arange(len(a))[:, None, None], a]
    cost = dict(zip(MODELS, np.moveaxis(pp, -1, 0)))
    delta = {l+r: cost[l]-cost[r] for l, r in PAIRS}
    old = {(r['source'], r['removed']): r for r in read(ROOT/'reports/source_stability/by_deletion.csv')}
    changes, cases = [], []
    for params in selected:
        g, extra, j = params['held_source'], params['removed'], params['slot']
        mask = src == g
        idx = np.flatnonzero(mask)
        modified = (a[mask, j, :] != a[mask, j, 0, None]).any(1)
        for i in idx[modified]:
            rec = dict(source=g, removed=extra, trace_id=data['trace_id'][i], ratio=data['ratio'][i])
            for k, m in enumerate(MODELS):
                rec[m+'_action'] = a[i, j, k]
                rec[m+'_pp'] = pp[i, j, k]
            changes.append(rec)
        gains = {p: d[mask, j].mean() for p, d in delta.items()}
        for pair in ('AV', 'AW', 'AH', 'AT'):
            np.testing.assert_allclose(gains[pair], float(old[g, extra][pair]), rtol=0., atol=1e-12)
        cases.append(dict(source=g, removed=extra, traces=len(idx)//2, **gains))
    write(out/'changes.csv', changes)
    write(out/'by_deletion.csv', cases)
    summary, ranges = [], []
    stats = np.column_stack([d.mean(1) for d in delta.values()])
    bounds = interval(stats.reshape(-1, 2, len(PAIRS)).mean(1))
    for j, (p, d) in enumerate(delta.items()):
        summary.append(dict(contrast=p, **distribution_gains(src, stats[:, j]),
                            lo=bounds[0, j], hi=bounds[1, j], severe_count=(d <= -1).sum(),
                            severe_contexts=(d <= -1).any(axis=1).sum()))
        for g in sorted(set(src)):
            row = d[src == g].mean(0)
            ranges.append(dict(source=g, contrast=p, minimum=row.min(), mean=row.mean(), maximum=row.max(),
                               better=(row > 1e-12).sum(), tied=(abs(row) <= 1e-12).sum(),
                               worse=(row < -1e-12).sum()))
    write(out/'summary.csv', summary)
    write(out/'ranges.csv', ranges)


def run(path, mat, out, jobs):
    data = load_dev(path)
    check(not out.exists() or not any(out.iterdir()), 'use an empty directory')
    names = sorted(set(data['source']))
    todo = [(path, mat, g) for n in (2, 3) for g in combinations(names, n)]
    fits = {}
    check(len(todo) == 165, 'unexpected task count')
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for omitted, preds, _ in pool.map(worker, todo):
            fits[omitted] = preds
    decisions = {pair: inner(data, fits, pair) for pair in combinations(names, 2)}
    a, rows = assemble(data, fits, decisions)
    out.mkdir(parents=True, exist_ok=True)
    write(out/'selection.csv', rows)
    report(data, out, a, rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--matrix', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--jobs', type=int, default=32)
    args = cli.parse_args()
    run(args.input, args.matrix, args.out, args.jobs)
