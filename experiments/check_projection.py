"""B21 audit with grouped bisection, independent CG fits, and B20 reference decisions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

from check_alignment import targets
from check_matrix_control import MATRIX, REPORTS, ROOT, load_matrix, verify_rows
from check_strength import table
from direction import softmin, temperature, transform
from local_ridge import calibrate, solve
from residual_cv import check
from strength import load_dev

FITTED = ('J', 'Z', 'N001', 'N200')
REFERENCE = ('A', 'V', 'W', 'X')


def group_rows(source, labels):
    """Keep capacities separate but use both optimal labels to define each cell."""
    cells = {}
    ids = np.empty(len(labels), dtype=int)
    for i in range(0, len(labels), 2):
        key = source[i], labels[i], labels[i+1]
        cell = cells.setdefault(key, len(cells))
        ids[i:i+2] = 2*cell, 2*cell+1
    return ids


def project(delta, group, reference):
    """Bisect each violated group-column independently, batching all active entries."""
    k = delta.shape[1]
    counts = np.bincount(group)
    buckets = group[:, None]*k + np.arange(k)
    quota = (counts[:, None]*reference).ravel()
    check((quota >= 0).all(), 'negative projection budget')
    active = np.zeros(len(quota), dtype=bool)
    active[buckets[delta < 0]] = True
    active &= quota > 0
    mask = active[buckets]
    u = delta.copy()
    u[quota[buckets] == 0] = 0.
    if active.any():
        # Compress group-column indices. Entries in other columns remain unchanged.
        index = np.cumsum(active)[buckets[mask]]-1
        d, total = delta[mask], quota[active]
        lo = np.zeros(len(total))
        hi = np.zeros_like(lo)
        np.maximum.at(hi, index, d)
        for _ in range(64):
            mid = (lo+hi)*.5
            mass = np.bincount(index, weights=np.maximum(d-mid[index], 0.))
            high_mass = mass > total
            lo = np.where(high_mass, mid, lo)
            hi = np.where(high_mass, hi, mid)
        u[mask] = np.maximum(d-((lo+hi)*.5)[index], 0.)
    check((u >= 0).all(), 'negative projected gap')
    sums = np.bincount(buckets.ravel(), weights=u.ravel()).reshape(reference.shape)
    error = float(np.max(np.abs(sums/counts[:, None]-reference)))
    check(error < 1e-11, 'group mean not preserved')
    return u, error, int(active.sum())


def refit(data, matrix, keys, split, held):
    test = data[split] == held
    train = ~test
    check(test.any() and train.any() and np.array_equal(test[::2], test[1::2]), 'broken pair')
    check(set(data['trace_id'][train]).isdisjoint(data['trace_id'][test]), 'trace overlap')
    labels = targets(data, train, keys)
    y = labels['W'].argmin(1)
    groups = group_rows(data['source'][train], y)
    diag = matrix[y, y, None]
    a = matrix[:, y].T-diag
    first = np.unique(groups, return_index=True)[1]
    reference = a[first]
    np.testing.assert_array_equal(a, reference[groups])
    check((a == 0).sum() == len(y) and (a >= 0).all(), 'invalid author diagonal')
    fitted, errors, columns = {}, [], []
    for src, name in [('W', 'Z'), ('P001', 'N001'), ('P200', 'N200')]:
        delta = a+(labels[src]-labels['B'])
        check((delta[np.arange(len(y)), y] == 0).all(), 'nonzero optimal gap')
        if name == 'Z':
            fitted['J'] = diag+np.maximum(delta, 0.)
        gaps, error, count = project(delta, groups, reference)
        fitted[name] = diag+gaps
        errors.append(error)
        columns.append(count)
    check(len(set(columns)) == 1, 'permutation changed violated columns')
    s, out = data['risk'][train], data['risk'][test]
    z, u = transform(data['x'][train], data['x'][test])
    tau = temperature(s)
    q = softmin(s, tau)
    pred, residuals, calibration = {}, [], []
    for name in FITTED:
        w, _, info = solve(z, fitted[name]-s, q, 'W')
        coef, norm = calibrate(z, w, tau)
        check(norm > 0, 'empty correction')
        residuals.append(float(info['kkt']))
        calibration.append(float(abs(np.linalg.norm(z@coef)/np.sqrt(len(z))-tau)))
        scores = out+u@coef
        check(np.isfinite(scores).all(), 'nonfinite scores')
        pred[name] = scores.argmin(1)
    check(max(calibration) < 1e-12, 'RMS mismatch')
    return split, test, pred, sum(columns), max(errors), max(residuals), max(calibration)


def run(path, matrix_path, report, jobs):
    data, matrix = load_dev(path), load_matrix(matrix_path)
    n = len(data['trace_id'])
    check(n == 6570 and len(set(data['trace_id'])) == 3285, 'wrong development cohort')
    for name in ('trace_id', 'source', 'fold'):
        np.testing.assert_array_equal(data[name][::2], data[name][1::2])
    np.testing.assert_array_equal(data['ratio'], np.tile(['0.001', '0.1'], 3285))
    keys = np.random.default_rng(282).random((200, 3285))
    fields = ('source', 'fold')
    splits = [(k, value) for k in fields for value in sorted(set(data[k]))]
    check(len(splits) == 15 and set(data['fold']) == set(range(1, 6)), 'wrong split count')
    actions = {k: {m: np.full(n, -1, dtype=int) for m in FITTED} for k in fields}
    columns, errors, residuals, calibration = [], [], [], []
    with ThreadPoolExecutor(max_workers=min(jobs, len(splits))) as pool:
        futures = [pool.submit(refit, data, matrix, keys, k, g) for k, g in splits]
        for future in futures:
            split, test, pred, count, error, kkt, rms = future.result()
            check((actions[split]['Z'][test] == -1).all(), 'duplicate evaluation rows')
            for name in FITTED:
                actions[split][name][test] = pred[name]
            columns.append(count)
            errors.append(error)
            residuals.append(kkt)
            calibration.append(rms)
    counts = {}
    for split in fields:
        old = REPORTS/'recenter'/split
        rows = table(old/'oof.csv')
        pred = actions[split]
        pred['A'] = data['risk'].argmin(1)
        for name in ('V', 'W', 'X'):
            pred[name] = np.array([int(r[name+'_action']) for r in rows])
        check(all(((a >= 0) & (a < 18)).all() for a in pred.values()), 'invalid action')
        verify_rows(data, pred, old, REFERENCE)
        counts[split] = verify_rows(data, pred, report/split, REFERENCE+FITTED)
    summary = dict(splits=len(splits), cg_fits=len(splits)*len(FITTED),
                   bisected_group_columns=sum(columns), checked_decisions=counts,
                   total_decisions=sum(counts.values()), max_abs_group_mean_error=max(errors),
                   max_relative_normal_equation_error=max(residuals), max_abs_rms_error=max(calibration))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--matrix', type=Path, default=ROOT/MATRIX)
    parser.add_argument('--report', type=Path, default=REPORTS/'projection')
    parser.add_argument('--jobs', type=int, default=15)
    args = parser.parse_args()
    run(args.input, args.matrix, args.report, args.jobs)
