"""Reconstruct B9 with dense normal equations and an exhaustive inner-step audit."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

for _variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_variable] = '1'

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from check_strength import exhaustive, table
from strength import load_dev

REPORT = Path(__file__).resolve().parents[1] / 'reports/local_ridge'
MODELS = 'QFGUEW'
FOLDS = range(1, 6)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def project(x, s, c, other):
    """Fit only the supplied rows. Use an action-major dense Gram matrix for W."""
    n, k = s.shape
    d = x.shape[1]
    mu, sd = x.mean(0), x.std(0)
    joined = (np.vstack([x, other]) - mu) / np.where(sd < 1e-12, 1., sd)
    radius = np.sqrt(np.maximum(d, np.einsum('ij,ij->i', joined, joined)))
    joined /= radius[:, None]
    joined -= joined[:n].mean(0)
    z = joined[:n]
    top = np.partition(s, 1, axis=1)[:, :2]
    gaps = top[:, 1] - top[:, 0]
    tau = np.quantile(gaps[gaps > 0], .5)
    require(np.isfinite(tau) and tau > 0, 'invalid temperature')
    q = np.exp((s.min(1, keepdims=True) - s)/tau)
    q /= q.sum(1, keepdims=True)
    t = np.sum(q*(1-q), axis=1)
    jac = -q[:, :, None]*q[:, None, :]
    ix = np.arange(k)
    jac[:, ix, ix] = q*(1-q)
    np.testing.assert_allclose(jac.sum(2), 0., atol=1e-14)
    h = np.eye(k) - np.ones((k, k))/k
    residual = c-s
    weighted = np.einsum('nij,nj->ni', jac, residual)
    rhs = z.T @ weighted
    raw = dict(Q=z.T @ (residual @ h), F=z.T @ np.einsum('nij,nj->ni', jac, c), G=rhs)
    penalties, errors, scales = {}, [], []
    for name in 'UEW':
        # Sum (not mean) normal equations use n * lambda. Scale from trace
        # over d times (k-1) coefficients after removing common output shifts.
        trace_j = np.full(n, (k-1)/k) if name == 'U' else t
        penalty = trace_j @ np.square(z).sum(1) / (d*(k-1))
        penalties[name] = float(penalty/n)
        if name == 'W':
            # H = blockdiag_j(Z' diag(q_j) Z) - M'M, row M_i = q_i (x) z_i.
            m = (q[:, :, None]*z[:, None, :]).reshape(n, k*d)
            matrix = -(m.T @ m)
            for j in range(k):
                idx = slice(j*d, (j+1)*d)
                matrix[idx, idx] += z.T @ (q[:, j, None]*z)
            np.testing.assert_allclose(np.trace(matrix), penalty*d*(k-1), rtol=1e-11)
            matrix.flat[::k*d+1] += penalty
            sol = cho_solve(cho_factor(matrix), rhs.T.ravel()).reshape(k, d).T
            grad = z.T @ np.einsum('nij,nj->ni', jac, z @ sol - residual)
            scale = np.linalg.norm(rhs)
        else:
            # Each right hand side is centered. On that subspace H acts as identity.
            weights = trace_j[:, None]/(k-1)
            matrix = z.T @ (weights*z) + penalty*np.eye(d)
            b = z.T @ (weights*(residual @ h))
            sol = cho_solve(cho_factor(matrix), b)
            grad = z.T @ (weights*((z @ sol - residual) @ h))
            scale = np.linalg.norm(b)
        raw[name] = sol
        errors.append(float(np.linalg.norm(grad+penalty*sol)/max(scale, 1e-30)))
    shifts = {}
    for name, coef in raw.items():
        rms = np.sqrt(np.mean(np.square(z @ coef).sum(1)))
        require(np.isfinite(rms) and rms > 0, 'invalid direction')
        adjusted = coef*(tau/rms)
        scales.append(float(abs(np.linalg.norm(z @ adjusted)/np.sqrt(n)-tau)))
        shifts[name] = joined[n:] @ adjusted
    require(max(errors) < 1e-10 and max(scales) < 1e-12, 'stationarity or scale failed')
    return shifts, penalties, max(errors), max(scales)


def fit(job):
    path, omit = job
    data = load_dev(path)
    held = np.isin(data['fold'], omit)
    tr = ~held
    require(held.sum() == len(omit)*1314 and tr.sum() in (3942, 5256), 'bad split')
    models, penalties, err, rms = project(data['x'][tr], data['risk'][tr], data['c'][tr], data['x'][held])
    by_fold = {j: {name: v[data['fold'][held] == j] for name, v in models.items()} for j in omit}
    return omit, by_fold, penalties, err, rms


def attained_gap(s, delta, pp, alpha, best):
    """Resolve an optimum lying exactly at a cutoff shifted by solver roundoff."""
    def gap(step):
        decisions = (s + step*delta).argmin(1)
        return abs(pp[np.arange(len(pp)), decisions].mean() - best)
    direct = gap(alpha)
    if direct <= 1e-12:
        return direct, 0.
    # Check for a competing line tied at the selected alpha. Never adjust the
    # reported outer decisions, even if an inner crossing requires this check.
    value = s + alpha*delta
    ii, jj = np.nonzero(value - value.min(1, keepdims=True) <= 1e-11)
    winner = value.argmin(1)[ii]
    den = delta[ii, jj] - delta[ii, winner]
    use = den != 0
    roots = (s[ii, winner]-s[ii, jj])[use] / den[use]
    matched = roots[(roots >= 0) & (roots <= 1) & (abs(roots-alpha) < 1e-9)]
    if not len(matched):
        return direct, 0.
    cuts = np.unique(np.r_[max(alpha-1e-9, 0.), matched, min(alpha+1e-9, 1.)])
    probes = np.r_[matched, (cuts[1:]+cuts[:-1])/2]
    return min((gap(v), abs(alpha-v)) for v in probes)


def check_fold(job):
    fold, data, fits, steps = job
    tr = data['fold'] != fold
    s, c, pp = [data[key][tr] for key in ('risk', 'c', 'pp')]
    inner = {name: np.full_like(s, np.nan) for name in MODELS}
    for j in FOLDS:
        if j == fold:
            continue
        prediction = fits[tuple(sorted((fold, j)))][0][j]
        for name in MODELS:
            inner[name][data['fold'][tr] == j] = prediction[name]
    require(all(np.isfinite(v).all() for v in inner.values()), 'unfilled inner predictions')
    _, penalties = fits[fold,]
    baseline = pp[np.arange(len(s)), s.argmin(1)].mean()
    probes, errors, shifts, penalty_errors = 0, [], [], []
    for name in [*MODELS, 'shared']:
        row = steps[fold, name]
        alpha = float(row['alpha'])
        require(0 <= alpha <= 1, 'strength outside [0,1]')
        if name in penalties:
            ref = penalties[name]
            penalty_errors.append(abs(float(row['lambda_outer'])/ref - 1))
        if name == 'shared':
            base, fifo, loss = [np.vstack([v, v]) for v in (s, c, pp)]
            delta = np.vstack([inner['U'], inner['W']])
        else:
            base, fifo, loss, delta = s, c, pp, inner[name]
        optimum, _, _, num = exhaustive(base, delta, fifo, loss)
        probes += num
        gap, adjustment = attained_gap(base, delta, loss, alpha, optimum[1])
        errors.extend([gap, abs(baseline-optimum[1]-float(row['inner_gain_pp']))])
        shifts.append(adjustment)
    require(max(errors) < 1e-12 and max(penalty_errors) < 1e-10, f'inner audit failed in fold {fold}')
    return probes, max(errors), max(shifts), max(penalty_errors)


def decisions(data, folder, mode, names, fits, steps):
    rows = table(folder/'oof.csv')
    for key in ('trace_id', 'source', 'ratio', 'fold'):
        np.testing.assert_array_equal(data[key].astype(str), [r[key] for r in rows])
    choices = {'A': data['risk'].argmin(1)}
    for name in names[1:]:
        choices[name] = np.full(len(rows), -1, dtype=int)
        for j in FOLDS:
            va = data['fold'] == j
            step_key = 'shared' if mode == 'shared' else name
            alpha = 1. if mode == 'unit' else float(steps[j, step_key]['alpha'])
            h = fits[j,][0][j][name]
            choices[name][va] = (data['risk'][va]+alpha*h).argmin(1)
    for name, chosen in choices.items():
        np.testing.assert_array_equal(chosen, [int(r[name+'_action']) for r in rows])
        np.testing.assert_allclose(data['pp'][np.arange(len(rows)), chosen], [float(r[name+'_pp']) for r in rows],
                                   atol=1e-13, rtol=0)
    return len(rows)*len(choices)


def run(path, report, jobs):
    data = load_dev(path)
    selection = table(report/'selection.csv')
    steps = {(int(r['fold']), r['model']): r for r in selection}
    require(len(steps) == len(selection) == 35, 'incorrect selection count')
    # Leaving out i and j produces the same fit for either ordering, so reuse
    # just the fitted direction, never the inner validation outcomes.
    masks = [(i,) for i in FOLDS]+list(combinations(FOLDS, 2))
    fits, kkt, rms = {}, [], []
    with ProcessPoolExecutor(max_workers=min(jobs, len(masks))) as pool:
        for omit, fitted, penalties, error, scale in pool.map(fit, [(path, m) for m in masks]):
            fits[omit] = fitted, penalties
            kkt.append(error)
            rms.append(scale)
    with ThreadPoolExecutor(max_workers=min(jobs, 5)) as pool:
        audit = list(pool.map(check_fold, [(i, data, fits, steps) for i in FOLDS]))
    totals = {mode: decisions(data, report/sub, mode, names, fits, steps)
              for sub, mode, names in [('', 'shared', 'AUEW'), ('individual', 'individual', 'AQFGUEW'),
                                       ('unit', 'unit', 'AUEW')]}
    result = dict(unique_training_sets=len(fits), ridge_fits=3*len(fits),
                  inner_searches=len(steps), all_pair_probes=sum(r[0] for r in audit),
                  checked_decisions=totals, max_relative_normal_equation_error=max(kkt),
                  max_abs_rms_error=max(rms), max_abs_inner_optimum_error=max(r[1] for r in audit),
                  max_inner_cutoff_displacement=max(r[2] for r in audit),
                  max_relative_penalty_error=max(r[3] for r in audit))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--report', type=Path, default=REPORT)
    parser.add_argument('--jobs', type=int, default=5)
    args = parser.parse_args()
    run(args.input, args.report, args.jobs)
