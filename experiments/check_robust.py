"""Dense B17 audit, including the 90 source deletions and the B16 path."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, permutations
import json
import os
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

from check_matrix_control import MATRIX, REPORTS, ROOT, load_matrix, verify_rows
from check_shrinkage import endpoints, require, table
from strength import load_dev

MODELS = 'AVWHTSRP'
SCORES = ('trace_gain', 'source_gain', 'worst')


def all_probes(base, direction):
    """Enumerate every pairwise intersection, even those above the minimum."""
    i, j = np.triu_indices(base.shape[1], 1)
    den = direction[:, i]-direction[:, j]
    gap = base[:, j]-base[:, i]
    keep = den != 0
    roots = gap[keep]/den[keep]
    cuts = np.unique(np.r_[0., roots[(roots > 0.) & (roots < 1.)], 1.])
    return np.sort(np.r_[cuts, (cuts[:-1]+cuts[1:])/2.])


def inner(data, fits, omit, record):
    """Evaluate all three objectives independently of the lower-envelope solver."""
    held = np.isin(data['source'], omit)
    src, s, pp = (data[key][~held] for key in ('source', 'risk', 'pp'))
    labels = sorted(set(src))
    require(len(labels) == 10-len(omit), 'wrong inner coverage')
    v, w = np.full_like(s, np.nan), np.full_like(s, np.nan)
    for g in labels:
        key = tuple(sorted((*omit, g)))
        v[src == g], w[src == g] = fits[key][g]
    require(np.isfinite(v).all() and np.isfinite(w).all(), 'missing inner fits')
    start, step = s+v, w-v
    left, right = start.argmin(1), (start+step).argmin(1)
    idx = np.arange(len(s))
    # When both endpoints agree, the same affine line wins throughout [0, 1].
    # Account for such rows in both objectives before skipping them in the sweep.
    fixed = pp[idx, s.argmin(1)]-pp[idx, left]
    active = np.flatnonzero(left != right)
    a, b = start[active], step[active]
    probes = all_probes(a, b)
    initial = fixed.mean(), np.mean([fixed[src == g].mean() for g in labels])
    groups = [(np.flatnonzero(src[active] == g), int((src == g).sum())) for g in labels]
    def calculate(betas):
        out = np.empty((len(betas), 3))
        for first in range(0, len(betas), 32):
            part = slice(first, first+32)
            winners = (a[None, :, :]+betas[part, None, None]*b[None, :, :]).argmin(axis=2)
            delta = pp[active, left[active]]-pp[active[None, :], winners]
            out[part, 0] = initial[0]+delta.sum(1)/len(src)
            out[part, 1] = initial[1]+sum(delta[:, rows].sum(1)/n for rows, n in groups)/len(groups)
        out[:, 2] = out[:, :2].min(1)
        return out
    curve = calculate(probes)
    best = curve.max(0)
    betas = np.array([float(record['beta_'+m]) for m in 'TSR'])
    require(((betas >= 0) & (betas <= 1)).all(), 'beta outside candidate interval')
    direct = calculate(betas)
    err, movement = [], []
    for j, m in enumerate('TSR'):
        def discrepancy(v):
            diffs = [abs(v[j]-best[j])]
            for ix, label in enumerate(SCORES):
                key = m+'_'+label
                if key in record:
                    diffs.append(abs(v[ix]-float(record[key])))
            return float(max(diffs))
        loss, shift = discrepancy(direct[j]), 0.
        if loss > 1e-12:
            # A recorded boundary can move slightly after an independent solve.
            # Test its adjacent intervals, never alter an outer-sample decision.
            nearby = probes[np.abs(probes-betas[j]) <= 1e-9]
            test = np.unique(np.clip(np.r_[nearby, nearby-1e-11, nearby+1e-11], 0., 1.))
            if len(test):
                loss, shift = min((discrepancy(v), float(abs(beta-betas[j])))
                                  for v, beta in zip(calculate(test), test))
        err.append(loss)
        movement.append(shift)
    require(max(err) < 1e-12, f'objective or optimum mismatch for {omit}: {err}')
    require(int(record['fallback']) == int(best[2] <= 0.), f'wrong fallback for {omit}')
    return len(probes), max(err), max(movement), int(record['fallback'])


def outer(data, fits, omit, held, row, b16=None):
    """Never perturb beta when verifying outer choices, including exact ties."""
    idx = np.flatnonzero(data['source'] == held)
    s = data['risk'][idx]
    v, w = fits[omit][held]
    beta = dict(V=0., W=1., H=.5, **{m: float(row['beta_'+m]) for m in 'TSR'})
    if b16 is not None:
        require(abs(beta['T']-float(b16['beta_T'])) <= 1e-12, 'B16 beta differs')
        beta.update(D=float(b16['beta_D']), F=float(b16['beta_F']))
    pred = {'A': s.argmin(1)}
    for m, weight in beta.items():
        pred[m] = (s+v+weight*(w-v)).argmin(1)
    pred['P'] = pred['A' if int(row['fallback']) else 'R']
    return idx, pred


def sparse(data, predicted, report, models):
    """Reconstruct the set of *all* changed rows and verify all selected losses."""
    lookup = {(r['source'], r['removed'], r['trace_id'], r['ratio']): r
              for r in table(report/'changes.csv')}
    require(len(lookup) == len(table(report/'changes.csv')), 'duplicate sparse record')
    count, present = 0, len(lookup)
    for (source, extra), (idx, pred) in predicted.items():
        changed = np.logical_or.reduce([pred[m] != pred['A'] for m in models])
        count += len(idx)*len(models)
        for j in np.flatnonzero(changed):
            i = idx[j]
            key = source, extra, data['trace_id'][i], data['ratio'][i]
            require(key in lookup, f'missing change for {key}')
            row = lookup.pop(key)
            for m in models:
                act = pred[m][j]
                require(act == int(row[m+'_action']), f'wrong {m} action for {key}')
                require(abs(data['pp'][i, act]-float(row[m+'_pp'])) < 1e-13, 'wrong action cost')
    require(not lookup, 'spurious changes')
    return count, present


def run(path, mat_path, report, jobs):
    data, mat = load_dev(path), load_matrix(mat_path)
    groups = sorted(set(data['source']))
    require(len(groups) == 10, 'wrong cohort')
    root = table(report/'selection.csv')
    stress = table(report/'stress/selection.csv')
    first = {r['held_source']: r for r in root}
    extra = {(r['held_source'], r['removed']): r for r in stress}
    previous = {(r['held_source'], r['removed']): r for r in table(REPORTS/'source_stability/selection.csv')}
    require(len(first) == len(root) == 10 and set(first) == set(groups), 'outer coverage')
    require(len(stress) == 90 and set(extra) == set(permutations(groups, 2)), 'incomplete deletions')
    require(set(previous) == set(extra), 'B16 coverage mismatch')
    splits = {}
    for g in groups:
        splits[g,] = first[g]
        for j, k in enumerate(name for name in groups if name != g):
            r = extra[g, k]
            require(int(r['slot']) == j, 'wrong extra-deletion index')
            for field in ('beta_T', 'beta_S', 'beta_R', 'fallback'):
                require(r[field] == extra[k, g][field], 'asymmetric inner selection')
            if g < k:
                splits[g, k] = r

    tasks = [item for k in (1, 2, 3) for item in combinations(groups, k)]
    fits, errors, calibration, train_counts = {}, [], [], []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(endpoints, data, mat, key) for key in tasks]
        for future in futures:
            key, values, kkt, rms, n = future.result()
            fits[key] = values
            errors.append(kkt)
            calibration.append(rms)
            train_counts.append(int(n))
        audits = {key: pool.submit(inner, data, fits, key, row) for key, row in splits.items()}
        tests = {key: result.result() for key, result in audits.items()}

    pred = {m: np.full(len(data['source']), -1, dtype=int) for m in MODELS}
    for g in groups:
        ix, output = outer(data, fits, (g,), g, first[g])
        for m in MODELS:
            pred[m][ix] = output[m]
    require(all((a >= 0).all() for a in pred.values()), 'missing outer predictions')
    root_count = verify_rows(data, pred, report, MODELS)
    deleted = {(g, k): outer(data, fits, tuple(sorted((g, k))), g, r, previous[g, k])
               for (g, k), r in extra.items()}
    n_stress, changed_stress = sparse(data, deleted, report/'stress', MODELS)
    n16, changed16 = sparse(data, deleted, REPORTS/'source_stability', 'AVWHTDF')
    summaries = {}
    for size, name in ((1, 'main'), (2, 'stress')):
        values = [v for k, v in tests.items() if len(k) == size]
        summaries[name] = dict(inner_searches=len(values), objectives=3*len(values),
                               all_pair_probes=sum(v[0] for v in values),
                               fallback_splits=sum(v[3] for v in values),
                               max_objective_error=max(v[1] for v in values),
                               max_cutoff_displacement=max(v[2] for v in values))
    result = dict(dense_factorizations=len(fits), endpoint_fits=len(fits)*2,
                  smallest_training_set=min(train_counts), largest_training_set=max(train_counts),
                  max_relative_normal_equation_error=max(errors), max_abs_rms_error=max(calibration),
                  checked_decisions=dict(B17=root_count, B17_stress=n_stress, B16=n16),
                  sparse_rows=dict(B17_stress=changed_stress, B16=changed16), **summaries)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--matrix', type=Path, default=ROOT/MATRIX)
    cli.add_argument('--report', type=Path, default=REPORTS/'robust_mix')
    cli.add_argument('--jobs', type=int, default=16)
    args = cli.parse_args()
    run(args.input, args.matrix, args.report, args.jobs)
