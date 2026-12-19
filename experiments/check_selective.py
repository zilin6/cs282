"""Audit B18 with independent dense ridge solves and nine deletion margins per dispute."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
import os
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

from check_matrix_control import MATRIX, REPORTS, ROOT, load_matrix, verify_rows
from check_shrinkage import endpoints, require, table
from strength import load_dev

MODELS = 'AVCWFGKR'


def reference(folder, model, n):
    rows = table(folder/'oof.csv')
    choices = np.array([int(r[model+'_action']) for r in rows])
    require(len(rows) == n and ((choices >= 0) & (choices < 18)).all(), 'invalid reference actions')
    return choices


def audit_pairs(data, pred, groups, fits, report):
    records = table(report/'pairs.csv')
    pairs = {(r['trace_id'], r['ratio'], r['source'], r['base']): r for r in records}
    require(len(pairs) == len(records), 'duplicate pair key')
    errors, distances, summary = [], [], {}
    for base, gate in [('V', 'G'), ('C', 'K')]:
        different = pred[base] != pred['W']
        pred[gate] = pred[base].copy()
        for src in groups:
            held = data['source'] == src
            local = np.flatnonzero(different[held])
            idx = np.flatnonzero(held)[local]
            if not len(idx):
                continue
            left, right = pred[base][idx], pred['W'][idx]
            rows = np.arange(len(idx))
            margins = []
            for extra in groups:
                if extra == src:
                    continue
                key = tuple(sorted((src, extra)))
                risk = data['risk'][idx] + fits[key][src][1][local]
                margins.append(risk[rows, left] - risk[rows, right])
            values = np.stack(margins, axis=1)
            require(values.shape == (len(idx), 9) and np.isfinite(values).all(), 'invalid margins')
            take = np.all(values > 0, axis=1)
            pred[gate][idx[take]] = right[take]
            distances.append(float(np.min(np.abs(values.min(1)))))
            for j, i in enumerate(idx):
                key = data['trace_id'][i], str(data['ratio'][i]), src, base
                require(key in pairs, f'missing pair {key}')
                record = pairs.pop(key)
                published = np.array([float(record[f'margin_{k}']) for k in range(9)])
                error = float(np.max(np.abs(published-values[j])))
                require(error <= 1e-9, f'margin mismatch {key}')
                require(int(record['adopt']) == int(take[j]) == int((published > 0).all()),
                        f'adoption mismatch {key}')
                errors.append(error)
        summary[gate] = dict(disagreements=int(different.sum()),
                             adopted=int((pred[gate] != pred[base]).sum()))
    require(not pairs and len(errors) == len(records), 'unexpected pair rows')
    return dict(gates=summary, checked_margins=9*len(errors), max_abs_margin_error=max(errors),
                min_distance_to_gate_boundary=min(distances))


def run(path, matrix_path, report, jobs):
    data, matrix = load_dev(path), load_matrix(matrix_path)
    groups = sorted(set(data['source']))
    n = len(data['source'])
    require(len(groups) == 10 and n == 6570, 'wrong development cohort')
    splits = [split for size in (1, 2) for split in combinations(groups, size)]
    fits, errors, calibration = {}, [], []
    with ThreadPoolExecutor(max_workers=min(jobs, len(splits))) as pool:
        futures = [pool.submit(endpoints, data, matrix, split) for split in splits]
        for future in futures:
            key, values, kkt, rms, _ = future.result()
            fits[key] = values
            errors.append(kkt)
            calibration.append(rms)
    b12, b17 = REPORTS/'matrix_control/source', REPORTS/'robust_mix'
    pred = dict(A=data['risk'].argmin(1), C=reference(b12, 'C', n), R=reference(b17, 'R', n))
    for k, model in enumerate('VW'):
        pred[model] = np.full(n, -1, dtype=int)
        for src in groups:
            held = data['source'] == src
            pred[model][held] = (data['risk'][held] + fits[src,][src][k]).argmin(1)
    # C and R are reference actions. Check their row keys and realized costs as well.
    verify_rows(data, pred, b12, 'AVCW')
    verify_rows(data, pred, b17, 'AVWR')
    pred['F'] = np.where(pred['V'] == pred['W'], pred['V'], pred['A'])
    result = audit_pairs(data, pred, groups, fits, report)
    result.update(dense_factorizations=len(fits), single_exclusions=len(groups),
                  double_exclusions=len(fits)-len(groups),
                  checked_decisions=verify_rows(data, pred, report, MODELS),
                  max_relative_normal_equation_error=max(errors), max_abs_rms_error=max(calibration))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--matrix', type=Path, default=ROOT/MATRIX)
    parser.add_argument('--report', type=Path, default=REPORTS/'selective')
    parser.add_argument('--jobs', type=int, default=12)
    args = parser.parse_args()
    run(args.input, args.matrix, args.report, args.jobs)
