"""B14. Explain the within-source to leave-source-out difference on identical rows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import numpy as np

from capacity import read
from direction import softmin, temperature, transform
from matrix_control import matrix, correct
from residual_cv import ROOT, SEED, check, interval, write
from strength import load_dev

CBS = 'Tencent CBS'
REPS = 100
BASE = ROOT/'reports/matrix_control'
TERMS = ('mixed', 'mixed_matched', 'out_matched', 'out', 'total_gap',
         'mixed_size', 'composition', 'out_size')


def subset(src, fold, target, f, rng):
    """Return trace masks. Only the larger pool is resampled."""
    same, test_fold = src == target, fold == f
    mixed, out = ~test_fold, ~same
    n = min(mixed.sum(), out.sum())
    train = np.zeros_like(same)
    if mixed.sum() > n:
        n_same = round(n * (same & mixed).sum() / mixed.sum())
        for mask, count in [(same, n_same), (~same, n-n_same)]:
            train[rng.choice(np.flatnonzero(mask & mixed), count, replace=False)] = True
        check(not (train & ~mixed).any(), 'outside mixed pool')
    else:
        train = mixed & out
        replacements = int((mixed & same).sum())
        train[rng.choice(np.flatnonzero(test_fold & out), replacements, replace=False)] = True
        check(not (train & same).any(), 'target source included')
    held = same & test_fold
    check(held.any() and train.sum() == n and not (train & held).any(), 'invalid paired sample')
    return train, held


def initialize(path, mat_path):
    global DATA, MAT
    DATA, MAT = load_dev(path), matrix(mat_path)


def worker(job):
    j, name, f, r = job
    data = DATA
    src, fold = data['source'][::2], data['fold'][::2]
    train, held = subset(src, fold, name, f, np.random.default_rng([SEED, j, f, r]))
    tr, va = train.repeat(2), held.repeat(2)
    x, s, c = (data[k][tr] for k in ('x', 'risk', 'c'))
    z, v = transform(x, data['x'][va])
    tau = temperature(s)
    q = softmin(s, tau)
    actions, errors = [], []
    for target in [MAT[:, c.argmin(1)].T, c]:
        a, info = correct(z, v, s, target, data['risk'][va], q, tau, 'W')
        actions.append(a)
        errors.append(info['kkt'])
    digest = hashlib.sha256(np.packbits(train, bitorder='little').tobytes()).hexdigest()
    record = dict(source=name, fold=f, repeat=r, sampled_pool='M' if name == CBS else 'O',
                  train_traces=train.sum(), held_traces=held.sum(), same_source=(train & (src == name)).sum(),
                  train_mask_sha256=digest, tau=tau, max_kkt=max(errors))
    return record, train, np.flatnonzero(va), np.column_stack(actions)


def observed(data, mode):
    rows = read(BASE/mode/'oof.csv')
    for k in ('trace_id', 'ratio', 'source', 'fold'):
        np.testing.assert_array_equal(data[k].astype(str), [r[k] for r in rows])
    acts = np.array([[int(r[m+'_action']) for m in 'AVW'] for r in rows])
    pp = np.take_along_axis(data['pp'], acts, axis=1)
    for i, m in enumerate('AVW'):
        np.testing.assert_array_equal(pp[:, i], [float(r[m+'_pp']) for r in rows])
    return acts, pp


def parts(m, mb, ob, o):
    """All input quantities are savings against the same frozen baseline."""
    split = np.stack([m, mb, ob, o, m-o, m-mb, mb-ob, ob-o], axis=-1)
    np.testing.assert_allclose(split[..., 4], split[..., 5:].sum(-1), atol=1e-13)
    return split


def slices(data):
    src = data['source']
    yield 'all', np.arange(len(src)), 2
    yield 'other_589', np.flatnonzero(src != CBS), 2
    for name in sorted(set(src)):
        yield 'source_'+name, np.flatnonzero(src == name), 2
    for group in ('0.001', '0.1'):
        yield 'ratio_'+group, np.flatnonzero(data['ratio'] == group), 1


def summarize(data, out, actions):
    mixed, fm = observed(data, '')
    other, fo = observed(data, 'source')
    np.testing.assert_array_equal(mixed[:, 0], other[:, 0])
    n = len(mixed)
    is_cbs = data['source'] == CBS
    one = data['source'] == 'Tencent Photo'
    check(one.sum() == 2, 'missing singleton')
    np.testing.assert_array_equal(actions[one], np.repeat(mixed[one, None, 1:], REPS, axis=1))
    costs = data['pp'][np.arange(n)[:, None, None], actions]
    base = fm[:, 0, None, None]
    gm = np.broadcast_to(base-fm[:, None, 1:], costs.shape)
    go = np.broadcast_to(base-fo[:, None, 1:], costs.shape)
    gmb = np.where(is_cbs[:, None, None], base-costs, gm)
    gob = np.where(is_cbs[:, None, None], go, base-costs)
    series = parts(gm, gmb, gob, go)
    average = series.mean(1)
    rows = []
    for i in range(n):
        meta = {k: data[k][i] for k in ('trace_id', 'source', 'fold', 'ratio')}
        row = dict(**meta, A_pp=fm[i, 0])
        for k, name in enumerate('VW'):
            row.update({f'{name}_{metric}': value for metric, value in zip(TERMS, average[i, k])})
            # Only chosen configurations are exposed, with their counts and regret.
            unique, counts = np.unique(actions[i, :, k], return_counts=True)
            row[name+'_observed'] = '|'.join(f'{a}:{count}:{data["pp"][i, a]}' for a, count in zip(unique, counts))
        rows.append(row)
    write(out/'paired.csv', rows)
    stats, reps = [], []
    for scope, idx, nc in slices(data):
        trace = average[idx].reshape(-1, nc, 2, len(TERMS)).mean(1)
        # Bootstrap only averages of hard-decision outcomes. Never treat repeats as traces.
        ci = interval(trace.reshape(len(trace), -1)).reshape(2, 2, -1) if len(trace)>1 else None
        trials = series[idx].mean(0)
        for k, name in enumerate('VW'):
            for j, term in enumerate(TERMS):
                y = trials[:, k, j]
                stats.append(dict(scope=scope, model=name, term=term, traces=len(trace),
                                  gain_pp=trace[:, k, j].mean(),
                                  lo=ci[0, k, j] if ci is not None else '',
                                  hi=ci[1, k, j] if ci is not None else '',
                                  draw_sd=y.std(ddof=1), mc_se=y.std(ddof=1)/np.sqrt(REPS)))
            for r in range(REPS):
                reps.append(dict(scope=scope, model=name, repeat=r, **dict(zip(TERMS, trials[r, k]))))
    write(out/'summary.csv', stats)
    write(out/'repeats.csv', reps)
    for row in stats:
        if row['scope'] in ('all', 'other_589', 'source_'+CBS) and row['term'] in TERMS[4:]:
            print(row['scope'], row['model'], row['term'], *[round(row[k], 7) for k in ('gain_pp','lo','hi','mc_se')])


def run(path, mat_path, out, jobs):
    data = load_dev(path)
    matrix(mat_path)
    check(not out.exists() or not any(out.iterdir()), 'use an empty directory')
    src, fold = data['source'][::2], data['fold'][::2]
    check(len(src) == 3285 and (src == CBS).sum() == 2696, 'wrong cohort')
    groups = [(i, s, f) for i, s in enumerate(sorted(set(src))) for f in sorted(set(fold[src == s]))]
    jobspec = [(i, s, int(f), r) for r in range(REPS) for i, s, f in groups]
    chosen = np.full((len(src)*2, REPS, 2), -1, dtype=np.int8)
    cover = {(s, int(f)): np.zeros(len(src), dtype=int) for _, s, f in groups}
    records = []
    print(len(jobspec), 'fits per model', len(groups), 'nonempty source/fold blocks', flush=True)
    with ProcessPoolExecutor(max_workers=jobs, initializer=initialize, initargs=(path, mat_path)) as pool:
        for k, (row, tr, idx, decisions) in enumerate(pool.map(worker, jobspec)):
            r = row['repeat']
            check((chosen[idx, r] < 0).all(), 'duplicate held-out action')
            chosen[idx, r] = decisions
            records.append(row)
            cover[row['source'], row['fold']] += tr
            if (k+1) % (len(groups)*20) == 0:
                print((k+1)//len(groups), 'repeats complete', flush=True)
    check((chosen >= 0).all(), 'unfilled decision')
    coverage = []
    for (s, f), counts in cover.items():
        pool = (fold != f) if s == CBS else (src != s)
        coverage.append(dict(source=s, fold=f, larger_pool=pool.sum(), seen=(counts>0).sum(),
                             min_uses=counts[pool].min(), max_uses=counts[pool].max()))
    out.mkdir(parents=True, exist_ok=True)
    write(out/'draws.csv', records)
    write(out/'coverage.csv', coverage)
    summarize(data, out, chosen)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--matrix', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--jobs', type=int, default=40)
    args = cli.parse_args()
    run(args.input, args.matrix, args.out, args.jobs)
