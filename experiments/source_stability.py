"""B16. Repeat B15 with one more training source completely removed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from capacity import read
from residual_cv import ROOT, check, interval, write
from shrinkage import CBS, worker, select
from strength import load_dev, choose

MODELS = 'AVWHTDF'
PAIRS = 'VT DT AT AV AD AW AH VH WH HT WT VF FT'.split()
B15 = ROOT/'reports/shrinkage'


def inner(data, fits, excluded):
    src = data['source']
    tr = ~np.isin(src, excluded)
    check(len(set(src[tr])) == 8, 'wrong inner cohort')
    pred = np.full((tr.sum(), 2, 18), np.nan)
    for g in sorted(set(src[tr])):
        key = tuple(sorted((*excluded, g)))
        pred[src[tr] == g] = fits[key][g]
    check(np.isfinite(pred).all(), 'omitted predictions')
    return select(data['risk'][tr], pred, data['c'][tr], data['pp'][tr])


def predict(data, fits, selections, old):
    src, s = data['source'], data['risk']
    groups = sorted(set(src))
    a = np.full((len(src), len(groups)-1, len(MODELS)), -1, dtype=np.int8)
    a[:, :, 0] = s.argmin(1)[:, None]
    details = []
    for g in groups:
        mask = src == g
        for j, extra in enumerate(k for k in groups if k != g):
            key = tuple(sorted((g, extra)))
            beta, stats = selections[key]
            held = fits[key][g]
            for m, b in {**beta, 'F': old[g]}.items():
                a[mask, j, MODELS.index(m)] = choose(s[mask]+held[:, 0], held[:, 1]-held[:, 0], b)
            details.append(dict(held_source=g, removed=extra, slot=j, beta_F=old[g],
                                train_traces=(~np.isin(src, key)).sum()//2, **stats))
    check((a >= 0).all() and (a < 18).all(), 'missing actions')
    return a, details


def analyze(data, out, a, selections):
    pp = data['pp'][np.arange(len(a))[:, None, None], a]
    cost = dict(zip(MODELS, np.moveaxis(pp, -1, 0)))
    deltas = np.stack([cost[l]-cost[r] for l, r in PAIRS], axis=-1)
    src = data['source']
    old = read(B15/'oof.csv')
    for k in ('trace_id', 'source', 'ratio'):
        np.testing.assert_array_equal(data[k], [r[k] for r in old])
    np.testing.assert_array_equal(a[:, 0, 0], [int(r['A_action']) for r in old])
    baseline = np.array([float(r['V_pp'])-float(r['T_pp']) for r in old])
    groups = sorted(set(src))
    changes, runs, ranges = [], [], []
    for row in selections:
        g, j = row['held_source'], row['slot']
        ix = np.flatnonzero(src == g)
        picks = a[ix, j, :]
        for i in ix[np.any(picks != picks[:, :1], axis=1)]:
            record = dict(source=g, removed=row['removed'], trace_id=data['trace_id'][i],
                          ratio=data['ratio'][i])
            for k, m in enumerate(MODELS):
                record[m+'_action'] = a[i, j, k]
                record[m+'_pp'] = pp[i, j, k]
            changes.append(record)
        v = deltas[ix, j, :]
        runs.append(dict(source=g, removed=row['removed'], traces=len(ix)//2,
                         **dict(zip(PAIRS, v.mean(0))),
                         VT_changes=(picks[:, 1] != picks[:, 4]).sum(),
                         DT_changes=(picks[:, 5] != picks[:, 4]).sum(),
                         T_large_harm=(v[:, PAIRS.index('AT')] <= -1).sum()))
    for g in groups:
        for p in PAIRS:
            vals = np.array([r[p] for r in runs if r['source'] == g])
            ranges.append(dict(source=g, contrast=p, minimum=vals.min(), mean=vals.mean(),
                          maximum=vals.max(), better=(vals > 1e-12).sum(),
                          tied=(abs(vals) <= 1e-12).sum(), worse=(vals < -1e-12).sum()))
    records, split = [], []
    for scope, keep in [('all', np.ones(len(a), bool)), ('other_589', src != CBS)] + [
                      ('source_'+g, src == g) for g in groups]:
        values = deltas[keep].mean(axis=1).reshape(-1, 2, len(PAIRS)).mean(axis=1)
        ci = interval(values) if len(values)>1 else None
        means = values.mean(0)
        for j, pair in enumerate(PAIRS):
            records.append(dict(scope=scope, traces=len(values), contrast=pair, gain_pp=means[j],
                                lo=ci[0, j] if ci is not None else '', hi=ci[1, j] if ci is not None else '',
                                source_equal_pp=np.mean([deltas[src==g, :, j].mean() for g in groups])
                                                if scope == 'all' else ''))
        before = baseline[keep].mean()
        frozen, retuned = means[PAIRS.index('VF')], means[PAIRS.index('VT')]
        np.testing.assert_allclose(retuned-frozen, means[PAIRS.index('FT')], atol=1e-13)
        split.append(dict(scope=scope, old_VT=before, new_VF=frozen, new_VT=retuned,
                          refit_effect=frozen-before, retune_effect=retuned-frozen))
    write(out/'changes.csv', changes)
    write(out/'by_deletion.csv', runs)
    write(out/'ranges.csv', ranges)
    write(out/'summary.csv', records)
    write(out/'decomposition.csv', split)
    for row in records[:len(PAIRS)]:
        print(row['contrast'], *[round(row[key], 7) for key in ('gain_pp', 'lo', 'hi', 'source_equal_pp')])


def run(path, mat, out, jobs):
    data = load_dev(path)
    check(not out.exists() or not any(out.iterdir()), 'use a new folder')
    groups = sorted(set(data['source']))
    spec = [(path, mat, omit) for k in (2, 3) for omit in combinations(groups, k)]
    check(len(spec) == 165, 'unexpected source count')
    fits, log = {}, []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for omit, predictions, records in pool.map(worker, spec):
            fits[omit] = predictions
            for row in records:
                log.append(dict(**row, **{'omitted': '|'.join(omit)}))
                del log[-1]['omit_1'], log[-1]['omit_2']
    old = {r['held_source']: float(r['beta_T']) for r in read(B15/'selection.csv')}
    selected = {pair: inner(data, fits, pair) for pair in combinations(groups, 2)}
    a, rows = predict(data, fits, selected, old)
    out.mkdir(parents=True, exist_ok=True)
    write(out/'selection.csv', rows)
    write(out/'fits.csv', log)
    analyze(data, out, a, rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--matrix', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--jobs', type=int, default=32)
    args = cli.parse_args()
    run(args.input, args.matrix, args.out, args.jobs)
