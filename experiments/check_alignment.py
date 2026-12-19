"""B19 independent audit of paired training targets via matrix-free conjugate gradients."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

from direction import softmin, temperature, transform
from local_ridge import calibrate, solve
from residual_cv import ROOT, check
from strength import load_dev

MODELS = ('W', 'B', 'P001', 'P200')


def targets(data, train, keys):
    """Use the original row order, shuffling whole traces only within training cells."""
    traces = np.flatnonzero(train[::2])
    truth = data['c'][train].reshape(len(traces), 2, -1)
    best = truth.argmin(axis=2)
    sources = data['source'][train][::2]
    cells = defaultdict(list)
    for i, label in enumerate(best):
        cells[sources[i], label[0], label[1]].append(i)
    mean = np.empty_like(truth)
    donor = np.full((2, len(traces)), -1, dtype=int)
    for members in cells.values():
        group = np.asarray(members)
        mean[group] = truth[group].mean(0)
        for k, draw in enumerate((0, 199)):
            donor[k, group] = sorted(members, key=lambda i: keys[draw, traces[i]])
    for order in donor:
        np.testing.assert_array_equal(np.sort(order), np.arange(len(traces)))
        np.testing.assert_array_equal(sources[order], sources)
        np.testing.assert_array_equal(best[order], best)
        check(train[2*traces[order]].all() and train[2*traces[order]+1].all(), 'held donor')
    return {m: y.reshape(-1, truth.shape[-1]) for m, y in zip(
        MODELS, (truth, mean, truth[donor[0]], truth[donor[1]]))}


def loss(pred, actual, weights):
    diff = pred - actual
    offset = np.sum(diff*weights, axis=1, keepdims=True)
    return np.sum(weights*np.square(diff-offset), axis=1)


def refit(data, keys, split, held):
    va = data[split] == held
    tr = ~va
    check(va.any() and tr.any() and np.array_equal(va[::2], va[1::2]), 'broken split')
    check(set(data['trace_id'][va]).isdisjoint(data['trace_id'][tr]), 'trace overlap')
    z, u = transform(data['x'][tr], data['x'][va])
    s, out = data['risk'][tr], data['risk'][va]
    tau = temperature(s)
    q, qout = softmin(s, tau), softmin(out, tau)
    rows = np.flatnonzero(va)
    results = {}
    for name, target in targets(data, tr, keys).items():
        w, _, info = solve(z, target-s, q, 'W')
        scaled, rms = calibrate(z, w, tau)
        check(rms > 0, 'empty fit')
        gap = abs(np.linalg.norm(z@scaled)/np.sqrt(len(z)) - tau)
        check(gap < 1e-12, 'calibration failed')
        scores = out + u@scaled
        actions = scores.argmin(1)
        raw = loss(out + u@w, data['c'][va], qout)
        calibrated = loss(scores, data['c'][va], qout)
        pp = data['pp'][rows, actions]
        margin = np.diff(np.sort(scores, axis=1)[:, :2], axis=1).min()
        results[name] = (actions, pp, raw, calibrated, info['kkt'], gap, margin)
    return split, str(held), rows, results


def run(path, report, jobs):
    data = load_dev(path)
    check(len(data['trace_id']) == 6570, 'wrong cohort')
    for name in ('trace_id', 'source', 'fold'):
        np.testing.assert_array_equal(data[name][::2], data[name][1::2])
    np.testing.assert_array_equal(data['ratio'], np.tile(['0.001', '0.1'], 3285))
    check(len(set(data['trace_id'])) == 3285, 'duplicate trace')
    splits = [(k, value) for k in ('fold', 'source') for value in sorted(set(data[k]))]
    check(len(splits) == 15 and set(data['fold']) == set(range(1, 6)), 'wrong split count')
    keys = np.random.default_rng(282).random((200, 3285))
    lookup = {}
    with (report/'audit.csv').open(encoding='utf-8', newline='') as stream:
        for r in csv.DictReader(stream):
            key = tuple(r[k] for k in ('split', 'held', 'trace_id', 'ratio', 'model'))
            check(key not in lookup, f'duplicate audit row {key}')
            lookup[key] = int(r['action']), float(r['pp']), float(r['raw']), float(r['scaled'])
    count = len(lookup)
    check(count == 2*len(data['c'])*len(MODELS), 'audit coverage mismatch')
    errors = np.zeros(3)
    residuals, calibration, margins = [], [], []
    with ThreadPoolExecutor(max_workers=min(jobs, len(splits))) as pool:
        futures = [pool.submit(refit, data, keys, k, g) for k, g in splits]
        for future in futures:
            split, held, idx, models = future.result()
            for model, (act, pp, raw, scaled, kkt, gap, margin) in models.items():
                records = [lookup.pop((split, held, data['trace_id'][i], data['ratio'][i], model))
                           for i in idx]
                expected = np.array(records)
                label = f'{split}/{held}/{model}'
                np.testing.assert_array_equal(act, expected[:, 0], err_msg=label)
                actual = np.column_stack((pp, raw, scaled))
                check(np.isfinite(expected).all() and np.isfinite(actual).all(), label)
                np.testing.assert_allclose(pp, expected[:, 1], atol=1e-13, rtol=0, err_msg=label)
                np.testing.assert_allclose(actual[:, 1:], expected[:, 2:], atol=1e-12,
                                           rtol=1e-9, err_msg=label)
                errors = np.maximum(errors, np.max(np.abs(actual-expected[:, 1:]), axis=0))
                residuals.append(float(kkt))
                calibration.append(float(gap))
                margins.append(float(margin))
    check(not lookup, 'unexpected audit records')
    summary = dict(splits=len(splits), cg_fits=len(residuals), checked_decisions=count,
                   checked_weighted_losses=2*count, max_abs_pp_error=float(errors[0]),
                   max_abs_raw_error=float(errors[1]), max_abs_scaled_error=float(errors[2]),
                   max_relative_normal_equation_error=max(residuals),
                   max_abs_rms_error=max(calibration), min_score_margin=min(margins))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--report', type=Path, default=ROOT/'reports/alignment')
    parser.add_argument('--jobs', type=int, default=15)
    args = parser.parse_args()
    run(args.input, args.report, args.jobs)
