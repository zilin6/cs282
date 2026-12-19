"""B15 audit: independent dense endpoint fits and exact nested source-held-out mixing checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
import os
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np

from check_local_ridge import attained_gap, require
from check_matrix_control import MATRIX, REPORTS, ROOT, load_matrix, solve_many, verify_rows
from check_strength import exhaustive, table
from strength import load_dev


def endpoints(data, matrix, excluded):
    """Fit one dense normal matrix with two RHS, using only non-excluded sources."""
    held = np.isin(data['source'], excluded)
    tr = ~held
    require(tr.any() and held.any() and np.array_equal(held[::2], held[1::2]), 'invalid source split')
    x, s, c = (data[k][tr] for k in ('x', 'risk', 'c'))
    sd = x.std(axis=0)
    z = (data['x']-x.mean(axis=0))/np.where(sd < 1e-12, 1., sd)
    z /= np.sqrt(np.maximum(z.shape[1], np.sum(z*z, axis=1, keepdims=True)))
    z -= z[tr].mean(axis=0)

    gaps = np.diff(np.sort(s, axis=1)[:, :2], axis=1).ravel()
    tau = np.quantile(gaps[gaps > 0], .5)
    q = np.exp((s.min(axis=1, keepdims=True)-s)/tau)
    q /= q.sum(axis=1, keepdims=True)
    v = matrix[:, c.argmin(axis=1)].T
    residual = np.stack([v-s, c-s], axis=2)
    w, rms, kkt = solve_many(z[tr], q, residual, local=True)
    require((rms > 0).all(), 'degenerate endpoint')
    directions, calibration = [], []
    for j in range(2):
        coef = w[:, :, j]*(tau/rms[j])
        calibration.append(abs(np.linalg.norm(z[tr]@coef)/np.sqrt(len(s))-tau))
        directions.append(z[held]@coef)
    require(max(calibration) < 1e-12, 'RMS calibration mismatch')
    projected = {src: tuple(a[data['source'][held] == src] for a in directions) for src in excluded}
    return excluded, projected, kkt, float(max(calibration)), len(s)//2


def inner_audit(data, sources, outer, fits, selection):
    """Pool the nine source predictions on rows not used in either fit."""
    tr = data['source'] != outer
    s, c, pp = (data[k][tr] for k in ('risk', 'c', 'pp'))
    hv, hw = np.full_like(s, np.nan), np.full_like(s, np.nan)
    for val in sources:
        if val == outer:
            continue
        group = data['source'][tr] == val
        omit = tuple(sorted((outer, val)))
        hv[group], hw[group] = fits[omit][val]
    require(np.isfinite(hv).all() and np.isfinite(hw).all(), 'incomplete inner coverage')
    base, delta = s+hv, hw-hv
    optimum, _, active, probes = exhaustive(base, delta, c, pp)

    def risk(beta):
        winner = (base+beta*delta).argmin(axis=1)
        return float(pp[np.arange(len(pp)), winner].mean())

    record = selection[outer]
    beta_t, beta_d = (float(record['beta_'+name]) for name in 'TD')
    require(0 <= beta_t <= 1 and beta_d in (0., 1.), 'invalid beta')
    expected = dict(V=risk(0.), W=risk(1.), H=risk(.5), T=optimum[1])
    expected['D'] = min(expected['V'], expected['W'])
    require(beta_d == float(expected['W'] < expected['V']-1e-14), 'endpoint choice mismatch')
    errors = [abs(float(record['inner_'+name+'_pp'])-value) for name, value in expected.items()]
    gap, movement = attained_gap(base, delta, pp, beta_t, optimum[1])
    require(max(gap, *errors) < 1e-12, f'inner objective mismatch for {outer}')
    return int(probes), int(active), float(max(gap, *errors)), float(movement)


def run(path, matrix_path, report, jobs):
    data, matrix = load_dev(path), load_matrix(matrix_path)
    sources = sorted(set(data['source']))
    rows = table(report/'selection.csv')
    selection = {r['held_source']: r for r in rows}
    require(len(sources) == len(rows) == 10 and set(selection) == set(sources), 'selection rows')
    groups = [(src,) for src in sources]+list(combinations(sources, 2))
    fits, errors, scales, ntrain = {}, [], [], []
    with ThreadPoolExecutor(max_workers=min(jobs, len(groups))) as pool:
        tasks = [pool.submit(endpoints, data, matrix, g) for g in groups]
        for future in tasks:
            split, values, kkt, rms_error, n = future.result()
            fits[split] = values
            errors.append(kkt)
            scales.append(rms_error)
            ntrain.append(n)
        audits = [pool.submit(inner_audit, data, sources, src, fits, selection) for src in sources]
        checks = [future.result() for future in audits]
    models = 'AVWHTD'
    pred = {m: np.full(len(data['source']), -1, dtype=int) for m in models}
    pred['A'] = data['risk'].argmin(axis=1)
    for src in sources:
        held = data['source'] == src
        hv, hw = fits[src,][src]
        beta = dict(V=0., W=1., H=.5, T=float(selection[src]['beta_T']), D=float(selection[src]['beta_D']))
        for name, value in beta.items():
            pred[name][held] = (data['risk'][held]+hv+value*(hw-hv)).argmin(axis=1)
    require(all((a >= 0).all() for a in pred.values()), 'incomplete outer predictions')
    count = verify_rows(data, pred, report, models)
    result = dict(outer_sources=len(sources), excluded_pairs=len(groups)-len(sources),
                  dense_factorizations=len(groups), endpoint_fits=len(groups)*2,
                  min_train_traces=min(ntrain), max_train_traces=max(ntrain),
                  checked_decisions=count, inner_searches=len(checks),
                  all_pair_probes=sum(a[0] for a in checks), inner_changed_endpoints=sum(a[1] for a in checks),
                  max_inner_risk_error=max(a[2] for a in checks), max_cutoff_displacement=max(a[3] for a in checks),
                  max_relative_normal_equation_error=max(errors), max_abs_rms_error=max(scales))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--matrix', type=Path, default=ROOT/MATRIX)
    parser.add_argument('--report', type=Path, default=REPORTS/'shrinkage')
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    run(args.input, args.matrix, args.report, args.jobs)
