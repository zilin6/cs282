"""B11. Leave each source out of correction fitting. The author model stays frozen."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

from capacity import labels, read, tables
from direction import softmin, temperature, transform
from local_ridge import calibrate, solve
from residual_cv import check, write
from strength import evaluate, load_dev

MODELS = 'AUCBW'
PAIRS = 'AW UW CW BW CB AC AB AU'.split()
LARGEST = 'Tencent CBS'


def fit_source(data, source):
    """Only prefixes and published scores enter for the held-out source."""
    held = data['source'] == source
    train = ~held
    check(held.any() and train.any() and np.array_equal(held[::2], held[1::2]),
          'empty split or unpaired trace')
    check(not set(data['trace_id'][train]).intersection(data['trace_id'][held]), 'trace overlap')
    z, v = transform(data['x'][train], data['x'][held])
    s, frozen = data['risk'][train], data['risk'][held]
    tau = temperature(s)
    q = softmin(s, tau)
    c = data['c'][train]
    group = (data['ratio'][train] == '0.1').astype(int)
    coarse, fine, _ = labels(c, group, tables(c, group))
    targets = dict(U=c, C=coarse, B=fine, W=c)
    actions, logs = [frozen.argmin(1)], []
    for name in MODELS[1:]:
        metric = 'U' if name == 'U' else 'W'
        w, _, info = solve(z, targets[name]-s, q, metric)
        coef, raw_rms = calibrate(z, w, tau)
        np.testing.assert_allclose(np.linalg.norm(z @ coef)/np.sqrt(len(z)),
                                   tau if raw_rms else 0., rtol=1e-10, atol=1e-13)
        scores = frozen + v @ coef
        check(np.isfinite(scores).all(), 'nonfinite score')
        actions.append(scores.argmin(1))
        logs.append(dict(held_source=source, model=name, layer='correction_only',
                         train_sources=len(set(data['source'][train])),
                         train_traces=train.sum()//2, held_traces=held.sum()//2,
                         train_contexts=train.sum(), held_contexts=held.sum(),
                         alpha=1., tau=tau, raw_rms=raw_rms, **info))
    return held, np.column_stack(actions), logs


def worker(job):
    path, source = job
    return fit_source(load_dev(path), source)


def transfer(source, pp, actions):
    """Pool the same fixed predictions three ways. No subset entails a refit."""
    check(np.array_equal(source[::2], source[1::2]), 'source mismatch across capacities')
    src = source[::2]
    groups = sorted(set(src))
    check(LARGEST in groups and len(groups) > 1, 'missing reference source')
    per_trace = np.take_along_axis(pp, actions, axis=1).reshape(-1, 2, len(MODELS)).mean(1)
    rows = []
    for a, b in PAIRS:
        diff = per_trace[:, MODELS.index(a)] - per_trace[:, MODELS.index(b)]
        means = np.array([diff[src == group].mean() for group in groups])
        rows.append(dict(first=a, second=b, trace_weighted_pp=diff.mean(),
                         source_equal_pp=means.mean(), without_tencent_cbs_pp=diff[src != LARGEST].mean(),
                         better_sources=(means > 1e-12).sum(), tied_sources=(abs(means) <= 1e-12).sum(),
                         worse_sources=(means < -1e-12).sum()))
    return rows


def run(path, out, jobs):
    check(not out.exists() or not any(out.iterdir()), 'use empty output directory')
    data = load_dev(path)
    sources = sorted(set(data['source']))
    check(len(sources) == 10 and len(data['source']) == 6570, 'wrong development cohort')
    actions = np.full((len(data['source']), len(MODELS)), -1, dtype=int)
    logs = []
    with ProcessPoolExecutor(max_workers=min(jobs, len(sources))) as pool:
        for held, chosen, details in pool.map(worker, [(path, source) for source in sources]):
            check((actions[held] < 0).all() and all(row['train_sources'] == 9 for row in details),
                  'duplicate prediction or incorrect source split')
            actions[held] = chosen
            logs.extend(details)
    check((actions >= 0).all() and len(logs) == 40, 'incomplete leave-one-source-out fits')
    np.testing.assert_array_equal(data['risk'].argmin(1), actions[:, 0])
    out.mkdir(parents=True, exist_ok=True)
    # OOF "source" identifies the held-out group. Retain the historical "fold"
    # field only for row checks against B9, never as a B11 split or estimate.
    evaluate(out, data, MODELS, PAIRS, actions)
    for filename in ('summary.csv', 'contrasts.csv'):
        report = out/filename
        write(report, [r for r in read(report) if not r['scope'].startswith('fold_')])
    write(out/'training.csv', logs)
    write(out/'transfer.csv', transfer(data['source'], data['pp'], actions))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=10)
    args = parser.parse_args()
    run(args.input, args.out, args.jobs)
