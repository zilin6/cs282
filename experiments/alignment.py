"""B19. Break training feature/cost alignment within source and two-label blocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from capacity import read
from check_matrix_control import solve_many
from direction import softmin, temperature, transform
from residual_cv import ROOT, SEED, check, interval, write
from strength import load_dev

DRAWS = 200
ANCHORS = {0: 'W', 1: 'B', 2: 'P001', DRAWS+1: 'P200'}


def blocked(costs, source, keys):
    """Inputs contain training rows only. Map each recipient trace to a donor trace."""
    n = len(source)//2
    check(len(source) == len(costs) == 2*n and n == keys.shape[1], 'wrong training size')
    check(np.array_equal(source[::2], source[1::2]), 'inconsistent source')
    pair = costs.reshape(n, 2, -1)
    _, src = np.unique(source[::2], return_inverse=True)
    cells, group, counts = np.unique(np.column_stack((src, pair.argmin(2))), axis=0,
                                     return_inverse=True, return_counts=True)
    donors = np.tile(np.arange(n), (len(keys), 1))
    means = np.empty_like(pair)
    for j in range(len(cells)):
        ids = np.flatnonzero(group == j)
        means[ids] = pair[ids].mean(0)
        if len(ids) > 1:
            donors[:, ids] = ids[np.argsort(keys[:, ids], axis=1, kind='stable')]
    check((np.sort(donors, axis=1) == np.arange(n)).all(), 'not a permutation')
    check((group[donors] == group).all(), 'stratum changed')
    return means.reshape(costs.shape), donors, counts


def local_loss(error, q):
    # scene x action x draw, q is based on the original author scores.
    mean = np.einsum('ij,ijk->ik', q, error)
    return np.einsum('ij,ijk,ijk->ik', q, error, error) - mean**2


def fit(z, other, risk, c, means, donors, valid_risk):
    """Factor the fixed ridge system once for all training target columns."""
    tau = temperature(risk)
    q = softmin(risk, tau)
    rhs = np.empty((*risk.shape, len(donors)+2))
    rhs[:, :, 0] = c
    rhs[:, :, 1] = means
    rhs[:, :, 2:] = c.reshape(-1, 2, c.shape[1])[donors].reshape(len(donors), *c.shape).transpose(1, 2, 0)
    rhs -= risk[:, :, None]
    coef, rms, err = solve_many(z, q, rhs, local=True)
    check((rms > 0).all(), 'degenerate solution')
    h = (other @ coef.reshape(z.shape[1], -1)).reshape(*valid_risk.shape, len(rms))
    adjusted = h*(tau/rms)
    chosen = (valid_risk[:, :, None] + adjusted).argmin(1)
    return chosen, h, adjusted, tau, err


def worker(job):
    path, field, held = job
    data = load_dev(path)
    va = data[field] == held
    tr = ~va
    check(va.any() and tr.any() and np.array_equal(va[::2], va[1::2]), 'unpaired rows')
    src, c, s, x = (data[k] for k in ('source', 'c', 'risk', 'x'))
    keys = np.random.default_rng(SEED).random((DRAWS, len(src)//2))
    means, donors, counts = blocked(c[tr], src[tr], keys[:, tr[::2]])
    z, other = transform(x[tr], x[va])
    chosen, h, adjusted, tau, err = fit(z, other, s[tr], c[tr], means, donors, s[va])
    # Evaluate only after all actions have been selected.
    q = softmin(s[va], tau)
    residual = (c[va]-s[va])[:, :, None]
    raw = local_loss(h-residual, q)
    scaled = local_loss(adjusted-residual, q)
    moved = (donors != np.arange(donors.shape[1])).sum(1)
    coverage = dict(split=field, held=held, train=tr.sum()//2, evaluated=va.sum()//2,
                    cells=len(counts), fixed_singletons=(counts == 1).sum(),
                    movable=counts[counts > 1].sum(), expected_moved=tr.sum()//2-len(counts),
                    mean_moved=moved.mean(), min_moved=moved.min(), max_moved=moved.max(),
                    max_kkt=err)
    return field, va, chosen, raw, scaled, coverage


def compare(src, pp, cost_raw, cost_scaled):
    # Contrasts are improvements (left loss minus right loss).
    outputs = []
    for metric, value in [('pp', pp), ('raw', cost_raw), ('scaled', cost_scaled)]:
        w, b, random = value[:, 0], value[:, 1], value[:, 2:]
        d = random.mean(1)
        effects = np.column_stack((d-w, b-w, d-b))
        np.testing.assert_allclose(effects[:, 0], effects[:, 1]+effects[:, 2], atol=1e-12)
        low, high = interval(effects.reshape(-1, 2, 3).mean(1))
        names = sorted(set(src))
        for scope in ['all', *names]:
            mask = np.ones(len(src), bool) if scope == 'all' else src == scope
            for j, key in enumerate(('PW', 'BW', 'PB')):
                vals = effects[mask, j]
                left, right = {'P': d, 'W': w, 'B': b}[key[0]], {'W': w, 'B': b}[key[1]]
                outputs.append(dict(scope=scope, metric=metric, contrast=key,
                                    traces=mask.sum()//2, left=left[mask].mean(), right=right[mask].mean(),
                                    gain=vals.mean(), lo=low[j] if scope == 'all' else '',
                                    hi=high[j] if scope == 'all' else '',
                                    source_equal=np.mean([effects[src == s, j].mean() for s in names])
                                    if scope == 'all' else ''))
    return outputs


def summarize(data, field, arrays, out):
    acts, raw, scaled = arrays
    src = data['source']
    check((acts >= 0).all() and np.isfinite(raw+scaled).all(), 'missing held-out predictions')
    ref = ROOT/'reports/matrix_control'
    rows = read((ref if field == 'fold' else ref/'source')/'oof.csv')
    for key in ('trace_id', 'ratio', 'source'):
        np.testing.assert_array_equal(data[key], [r[key] for r in rows])
    np.testing.assert_array_equal(acts[:, 0], [int(r['W_action']) for r in rows])
    pp = np.take_along_axis(data['pp'], acts, axis=1)
    np.testing.assert_allclose(pp[:, 0], [float(r['W_pp']) for r in rows], rtol=0, atol=1e-14)
    tables = compare(src, pp, raw, scaled)
    pooled = pp.mean(0)
    equal = np.mean([pp[src == k].mean(0) for k in sorted(set(src))], axis=0)
    draws = [dict(split=field, model=m, mean_pp=pooled[j], source_pp=equal[j],
                  raw=raw[:, j].mean(), scaled=scaled[:, j].mean(),
                  changes_vs_W=(acts[:, j] != acts[:, 0]).sum(),
                  severe_vs_W=(pp[:, j]-pp[:, 0] >= 1).sum())
             for j, m in enumerate(['W', 'B']+[f'P{k+1:03d}' for k in range(DRAWS)])]
    write(out/(field+'_effects.csv'), tables)
    write(out/(field+'_draws.csv'), draws)
    audit, frequency = [], []
    for i in range(len(acts)):
        block = dict(split=field, held=data[field][i], trace_id=data['trace_id'][i],
                     source=src[i], ratio=data['ratio'][i])
        for j, name in ANCHORS.items():
            audit.append(dict(**block, model=name, action=acts[i, j], pp=pp[i, j],
                              raw=raw[i, j], scaled=scaled[i, j]))
        counts = np.bincount(acts[i, 2:], minlength=18)
        for a in np.flatnonzero(counts):
            frequency.append(dict(**block, action=a, count=counts[a], pp=data['pp'][i, a]))
    write(out/(field+'_frequency.csv'), frequency)
    print(field, 'first two are W and B', pooled[:2], 'mean(P)', pooled[2:].mean())
    for row in tables:
        if row['scope'] == 'all':
            print(field, row['metric'], row['contrast'], row['gain'], row['lo'], row['hi'],
                  'source', row['source_equal'])
    metrics = []
    for name in ('mean_pp', 'source_pp', 'raw', 'scaled'):
        diff = np.array([r[name]-draws[0][name] for r in draws[2:]])
        metrics.append(dict(split=field, metric=name, repetitions=len(diff), P_minus_W=diff.mean(),
                            sd=diff.std(ddof=1), mc_se=diff.std(ddof=1)/np.sqrt(len(diff)),
                            q025=np.quantile(diff, .025), q975=np.quantile(diff, .975),
                            W_lower=(diff > 0).sum(), ties=(diff == 0).sum()))
    return audit, metrics


def run(path, out, jobs):
    data = load_dev(path)
    check(not out.exists() or not any(out.iterdir()), 'use a fresh output directory')
    shape = (len(data['source']), DRAWS+2)
    spec = [(path, f, g) for f in ('source', 'fold') for g in sorted(set(data[f]))]
    check(len(spec) == 15, 'unexpected split count')
    result = {f: (np.full(shape, -1, dtype=np.int8), np.full(shape, np.nan), np.full(shape, np.nan))
              for f in ('fold', 'source')}
    coverage, audit, mc = [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for field, mask, acts, raw, scaled, info in pool.map(worker, spec):
            check((result[field][0][mask] < 0).all(), 'overlapping validation')
            for dest, values in zip(result[field], (acts, raw, scaled)):
                dest[mask] = values
            coverage.append(info)
    out.mkdir(parents=True, exist_ok=True)
    for field in ('source', 'fold'):
        rows, summary = summarize(data, field, result[field], out)
        audit.extend(rows)
        mc.extend(summary)
    write(out/'audit.csv', audit)
    write(out/'mc.csv', mc)
    write(out/'coverage.csv', coverage)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--jobs', type=int, default=15)
    args = cli.parse_args()
    run(args.input, args.out, args.jobs)
