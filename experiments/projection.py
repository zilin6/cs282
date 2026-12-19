"""B21. Project each block of recentered excess costs onto a scaled simplex."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from alignment import blocked, fit, DRAWS
from capacity import read
from direction import transform
from matrix_control import matrix
from residual_cv import ROOT, SEED, check, interval, write
from strength import load_dev

MODELS = (*'AVWXJZ', 'N001', 'N200')
PAIRS = ('XZ', 'VZ', 'XJ', 'JZ', 'WZ', 'AZ', 'AV', 'AX', 'AW', 'AJ')
PREV = ROOT/'reports/recenter'


def simplex(d, total):
    """Nearest nonnegative column vectors preserving each column's existing sum."""
    check(d.ndim == 2 and d.shape[1] == len(total) and len(d) > 0, 'bad shape')
    check(np.isfinite(d).all() and (total >= 0).all(), 'bad input')
    np.testing.assert_allclose(d.sum(0), total, atol=1e-11, rtol=1e-12)
    pos = (d.min(0) < 0) & (total > 0)
    u = d.copy()
    u[:, total == 0] = 0.
    if pos.any():
        b = np.sort(d[:, pos], axis=0)[::-1]
        threshold = (b.cumsum(0)-total[pos])/np.arange(1, len(d)+1)[:, None]
        k = (b > threshold).sum(0)
        check((k > 0).all(), 'empty active set')
        theta = threshold[k-1, np.arange(len(k))]
        u[:, pos] = np.maximum(d[:, pos]-theta, 0.)
    return u


def project(c, means, src, mat):
    """Training labels only. Group by source, both winners, and then by capacity."""
    y = c.argmin(1)
    v = mat[:, y].T
    x = v+(c-means)
    row = np.arange(len(c))
    floor = x[row, y][:, None]
    np.testing.assert_array_equal(floor[:, 0], mat[y, y])
    np.testing.assert_array_equal(c[row, y], np.zeros(len(y)))
    np.testing.assert_array_equal(mat.argmin(0), np.arange(len(mat)))
    d = x-floor
    j = np.maximum(d, 0.)+floor
    z = np.empty_like(x)
    _, source = np.unique(src[::2], return_inverse=True)
    keys, group = np.unique(np.column_stack((source, y[::2], y[1::2])), axis=0, return_inverse=True)
    mean_error = clip_error = 0.
    for cell in range(len(keys)):
        ids = 2*np.flatnonzero(group == cell)
        for index in (ids, ids+1):
            budget = len(index)*(v[index[0]]-floor[index[0]])
            z[index] = simplex(d[index], budget)+floor[index]
            mean_error = max(mean_error, abs(z[index].mean(0)-v[index[0]]).max())
            clip_error = max(clip_error, abs(j[index].mean(0)-v[index[0]]).max())
    check(mean_error < 1e-12 and (z >= floor).all(), 'constraint violation')
    np.testing.assert_array_equal(z[row, y], floor[:, 0])
    energy = np.square(x-v).sum()
    projected = np.square(z-v).sum()
    check(projected <= energy+1e-12, 'projection increased distance from a feasible point')
    stats = dict(train_rows=len(y), violations=(d.min(1) < 0).sum(),
                 projected_violations=(z.min(1) < floor[:, 0]).sum(),
                 projected_ties=((z == floor).sum(1) > 1).sum(),
                 new_ties=(((z == floor).sum(1) > 1) & ((x == floor).sum(1) == 1)).sum(),
                 max_mean_error=mean_error, max_clip_mean_error=clip_error,
                 retained_energy=projected/energy if energy else 1.)
    return z, j, stats


def worker(job):
    path, mat, field, held = job
    data = load_dev(path)
    va = data[field] == held
    tr = ~va
    check(tr.any() and va.any() and np.array_equal(va[::2], va[1::2]), 'unpaired split')
    z, other = transform(data['x'][tr], data['x'][va])
    src, c = data['source'][tr], data['c'][tr]
    keys = np.random.default_rng(SEED).random((DRAWS, len(va)//2))
    means, donor, stats = blocked(c, src, keys[:, tr[::2]])
    projected, clipped, info = project(c, means, src, matrix(mat))
    # B19's batch fitter takes a main target, a second fixed control, and donor indices.
    acts, _, _, _, kkt = fit(z, other, data['risk'][tr], projected, clipped, donor, data['risk'][va])
    return field, va, acts, dict(split=field, held=held, cells=len(stats), max_kkt=kkt, **info)


def report(data, folder, field, decisions):
    check((decisions >= 0).all(), 'incomplete prediction')
    folder.mkdir(parents=True)
    prior = read(PREV/field/'oof.csv')
    src = data['source']
    groups = sorted(set(src))
    for k in ('trace_id', 'source', 'ratio'):
        np.testing.assert_array_equal(data[k], [r[k] for r in prior])
    acts = {m: np.array([int(r[m+'_action']) for r in prior]) for m in 'AVWX'}
    acts.update(Z=decisions[:, 0], J=decisions[:, 1], N001=decisions[:, 2], N200=decisions[:, -1])
    ix = np.arange(len(src))
    cost = {m: data['pp'][ix, a] for m, a in acts.items()}
    shuffled = np.take_along_axis(data['pp'], decisions[:, 2:], axis=1)
    cost['N'] = shuffled.mean(1)
    cost['Q'] = np.array([float(r['Q_pp']) for r in prior])
    rows = []
    for i in ix:
        record = {k: data[k][i] for k in ('trace_id', 'source', 'fold', 'ratio')}
        for m in MODELS:
            record[m+'_action'] = acts[m][i]
            record[m+'_pp'] = cost[m][i]
        rows.append(dict(**record, N_pp=cost['N'][i]))
    write(folder/'oof.csv', rows)
    contrasts = {p: cost[p[0]]-cost[p[1]] for p in (*PAIRS, 'NZ', 'QX')}
    contrasts['interaction'] = contrasts['NZ']-contrasts['QX']
    lo, hi = interval(np.column_stack(list(contrasts.values())).reshape(-1, 2, len(contrasts)).mean(1))
    effects = []
    for group in ['all', *groups]:
        mask = src == group if group != 'all' else np.ones(len(src), bool)
        for j, (p, gain) in enumerate(contrasts.items()):
            v = gain[mask]
            effects.append(dict(scope=group, contrast=p, traces=mask.sum()//2, gain_pp=v.mean(),
                         source_equal=np.mean([gain[src == k].mean() for k in groups]) if group == 'all' else '',
                         lo=lo[j] if group == 'all' else '', hi=hi[j] if group == 'all' else '',
                         changes=(acts[p[0]][mask] != acts[p[1]][mask]).sum() if p in PAIRS else '',
                         wins=(v > 0).sum() if p in PAIRS else '', losses=(v < 0).sum() if p in PAIRS else '',
                         severe=(v <= -1).sum() if p in PAIRS else ''))
    write(folder/'effects.csv', effects)
    old = read(PREV/field/'draws.csv')
    qx = np.array([float(r['QX']) for r in old])
    nz = shuffled-cost['Z'][:, None]
    sim = dict(NZ=nz.mean(0), QX=qx, interaction=nz.mean(0)-qx,
               NZ_source=np.mean([nz[src == k].mean(0) for k in groups], axis=0))
    write(folder/'draws.csv', [dict(draw=j+1, **{k: v[j] for k, v in sim.items()}) for j in range(DRAWS)])
    write(folder/'mc.csv', [dict(contrast=k, mean=v.mean(), mc_se=v.std(ddof=1)/np.sqrt(DRAWS),
                                 positive=(v > 0).sum(), repetitions=DRAWS) for k, v in sim.items()])
    write(folder/'summary.csv', [dict(model=m, mean_pp=cost[m].mean(),
                    source_pp=np.mean([cost[m][src == g].mean() for g in groups]),
                    changed_vs_A=(acts[m] != acts['A']).sum() if m in acts else '',
                    severe_vs_A=((cost[m]-cost['A']) >= 1).sum() if m in acts else '')
                    for m in (*'AVWXJZ', 'N')])


def run(path, mat, out, jobs):
    data = load_dev(path)
    check(not out.exists() or not any(out.iterdir()), 'use an empty directory')
    spec = [(path, mat, f, g) for f in ('source', 'fold') for g in sorted(set(data[f]))]
    check(len(spec) == 15, 'wrong number of partitions')
    results = {f: np.full((len(data['source']), 2+DRAWS), -1, dtype=np.int8) for f in ('source', 'fold')}
    fits = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for field, mask, decisions, info in pool.map(worker, spec):
            check((results[field][mask] < 0).all(), 'overlapping evaluation set')
            results[field][mask] = decisions
            fits.append(info)
    for field, actions in results.items():
        report(data, out/field, field, actions)
    write(out/'fits.csv', fits)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--matrix', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--jobs', type=int, default=15)
    args = cli.parse_args()
    run(args.input, args.matrix, args.out, args.jobs)
