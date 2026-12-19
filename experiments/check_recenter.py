"""B20 independent matrix-free audit of recentered labels and both calibration rules."""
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
from direction import softmin, temperature, transform
from local_ridge import calibrate, solve
from residual_cv import check
from strength import load_dev

FITTED = ('V', 'B', 'W', 'X', 'Q001', 'Q200')
MODELS = ('A', *FITTED, 'D', 'E', 'F')


def additive_error(arrays):
    """Check X - V = W - B without constructing any of the four fits from the rest."""
    left = arrays['X'] - arrays['V']
    right = arrays['W'] - arrays['B']
    np.testing.assert_allclose(left, right, atol=1e-10, rtol=1e-9)
    return float(np.max(np.abs(left-right)))


def refit(data, matrix, keys, split, held):
    test = data[split] == held
    tr = ~test
    check(test.any() and tr.any() and np.array_equal(test[::2], test[1::2]), 'broken split')
    check(set(data['trace_id'][tr]).isdisjoint(data['trace_id'][test]), 'trace overlap')
    z, u = transform(data['x'][tr], data['x'][test])
    s, out = data['risk'][tr], data['risk'][test]
    tau = temperature(s)
    q = softmin(s, tau)
    labels = targets(data, tr, keys)
    b, w = labels['B'], labels['W']
    v = matrix[:, w.argmin(axis=1)].T
    y = dict(V=v, B=b, W=w, X=v+(w-b),
             Q001=v+(labels['P001']-b), Q200=v+(labels['P200']-b))
    raw, score, rms = {}, {}, {}
    residuals, calibration = [], []
    for name in FITTED:
        coef, _, info = solve(z, y[name]-s, q, 'W')
        adjusted, norm = calibrate(z, coef, tau)
        check(norm > 0, 'empty correction')
        rms[name] = norm
        raw[name] = coef
        score[name] = out + u@adjusted
        residuals.append(float(info['kkt']))
        calibration.append(float(abs(np.linalg.norm(z@adjusted)/np.sqrt(len(z))-tau)))
    check(max(calibration) < 1e-12, 'RMS mismatch')
    projected = {k: u@raw[k] for k in 'VBWX'}
    shared = {k: h*(tau/rms['V']) for k, h in projected.items()}
    np.testing.assert_allclose(out+shared['V'], score['V'], rtol=1e-12, atol=1e-13)
    for name, origin in zip('DEF', 'BWX'):
        score[name] = out+shared[origin]
    score['A'] = out
    check(all(np.isfinite(a).all() for a in score.values()), 'nonfinite scores')
    pred = {name: a.argmin(axis=1) for name, a in score.items()}
    diag = dict(max_relative_normal_equation_error=max(residuals),
                max_abs_rms_error=max(calibration),
                max_abs_coefficient_identity_error=additive_error(raw),
                max_abs_raw_identity_error=additive_error(projected),
                max_abs_shared_identity_error=additive_error(shared))
    return split, test, pred, diag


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
    actions = {k: {m: np.full(n, -1, dtype=int) for m in MODELS} for k in fields}
    errors = []
    with ThreadPoolExecutor(max_workers=min(jobs, len(splits))) as pool:
        futures = [pool.submit(refit, data, matrix, keys, k, g) for k, g in splits]
        for future in futures:
            split, test, pred, diag = future.result()
            check((actions[split]['A'][test] == -1).all(), 'duplicate evaluation rows')
            for name in MODELS:
                actions[split][name][test] = pred[name]
            errors.append(diag)
    counts = {}
    for split in fields:
        models = actions[split]
        check(all((a >= 0).all() for a in models.values()), 'incomplete evaluations')
        counts[split] = verify_rows(data, models, report/split, MODELS)
        b12 = REPORTS/'matrix_control'
        verify_rows(data, models, b12/'source' if split == 'source' else b12, 'AVW')
    summary = dict(splits=len(splits), cg_fits=len(splits)*len(FITTED),
                   checked_decisions=counts, total_decisions=sum(counts.values()))
    summary.update({k: max(item[k] for item in errors) for k in errors[0]})
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--matrix', type=Path, default=ROOT/MATRIX)
    parser.add_argument('--report', type=Path, default=REPORTS/'recenter')
    parser.add_argument('--jobs', type=int, default=15)
    args = parser.parse_args()
    run(args.input, args.matrix, args.report, args.jobs)
