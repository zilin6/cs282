"""B13. Separate global action weighting from context-specific loss curvature."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

from capacity import read
from direction import softmin, temperature, transform
from local_ridge import calibrate
from matrix_control import correct, matrix
from residual_cv import ROOT, check, write
from strength import evaluate, load_dev

MODELS = 'ARKVEPW'
PAIRS = 'KV RK RV PW EP EW AV AW VW'.split()


def shape_control(q):
    """Pooled J with unit trace. Use training rows only."""
    k = q.shape[1]
    diagonal = q*(1-q)
    t = diagonal.sum(1)
    check(t.sum() > 0, 'zero local curvature')
    pooled = -(q.T @ q)
    idx = np.arange(k)
    pooled[idx, idx] = diagonal.sum(0)
    shape = pooled/t.sum()
    # Independently build the two per-row matrices to audit both invariants.
    local = -q[:, :, None]*q[:, None, :]
    local[:, idx, idx] = diagonal
    global_j = t[:, None, None]*shape
    trace_error = float(np.max(np.abs(global_j.trace(axis1=1, axis2=2)-t)))
    sum_error = float(np.max(np.abs(global_j.sum(0)-local.sum(0))))
    check(trace_error < 1e-12 and sum_error < 1e-9, 'loss curvature mismatch')
    return t, shape, trace_error, sum_error


def global_solution(z, target, t, shape):
    """Solve A W B + lambda W = Z' diag(t) target B / n by two eigensystems."""
    n, d = z.shape
    k = shape.shape[0]
    lam = float(np.square(z).sum(axis=1) @ t / (n*d*(k-1)))
    check(lam > 0, 'zero ridge coefficient')
    weighted = z.T*t/n
    a = weighted @ z
    rhs = weighted @ target @ shape
    x, u = np.linalg.eigh(a)
    y, v = np.linalg.eigh(shape)
    den = x[:, None]*y[None, :] + lam
    check(den.min() > 0, 'nonpositive Sylvester denominator')
    w = u @ ((u.T @ rhs @ v)/den) @ v.T
    # Re-evaluate stationarity from individual row residuals, before RMS scaling.
    gradient = z.T @ (t[:, None]*((z @ w - target) @ shape))/n + lam*w
    err = float(np.linalg.norm(gradient)/max(np.linalg.norm(rhs), 1e-30))
    check(np.isfinite(err) and err < 1e-10, 'global ridge solve failed')
    return w, dict(penalty=lam, iterations=0, kkt=err)


def fit(job):
    path, author_path, field, group = job
    data, mat = load_dev(path), matrix(author_path)
    held = data[field] == group
    tr = ~held
    check(tr.any() and held.any() and np.array_equal(held[::2], held[1::2]), 'bad split')
    z, v = transform(data['x'][tr], data['x'][held])
    s, other, c = data['risk'][tr], data['risk'][held], data['c'][tr]
    tau = temperature(s)
    q = softmin(s, tau)
    t, shape, trace_error, sum_error = shape_control(q)
    acts, notes = [other.argmin(1)], []
    for names, target in [('RKV', mat[:, c.argmin(1)].T), ('EPW', c)]:
        for key, loss in zip(names, ['E', 'global', 'W']):
            if loss == 'global':
                w, info = global_solution(z, target-s, t, shape)
                coef, rms = calibrate(z, w, tau)
                scores = other + v @ coef
                check(np.isfinite(scores).all(), 'invalid prediction')
                pred, info = scores.argmin(1), dict(**info, raw_rms=rms)
            else:
                pred, info = correct(z, v, s, target, other, q, tau, loss)
            acts.append(pred)
            notes.append(dict(held=group, train_n=tr.sum(), held_n=held.sum(), tau=tau, model=key,
                              **info, trace_error=trace_error, sum_error=sum_error))
    check(len({r['penalty'] for r in notes}) == 1, 'inconsistent regularization')
    return field, held, np.column_stack(acts), notes


def previous(field, data, actions):
    reference = ROOT/'reports/matrix_control'
    if field == 'source':
        reference = reference/'source'
    refs = [('AVW', reference)]
    if field == 'fold':
        refs.append(('E', ROOT/'reports/local_ridge/unit'))
    for models, folder in refs:
        rows = read(folder/'oof.csv')
        for key in ('trace_id', 'fold', 'ratio', 'source'):
            np.testing.assert_array_equal(data[key].astype(str), [r[key] for r in rows])
        for name in models:
            chosen = actions[:, MODELS.index(name)]
            np.testing.assert_array_equal(chosen, [int(r[name+'_action']) for r in rows])
            np.testing.assert_array_equal(data['pp'][np.arange(len(rows)), chosen],
                                          [float(r[name+'_pp']) for r in rows])


def effects(folder, data, actions):
    """Use the paired intervals in contrasts.csv. Reweight unchanged decisions by source."""
    traces = np.take_along_axis(data['pp'], actions, axis=1).reshape(-1, 2, len(MODELS)).mean(1)
    src = data['source'][::2]
    rows = []
    for r in read(folder/'contrasts.csv'):
        if r['scope'] != 'all':
            continue
        a, b = r['first'], r['second']
        gain = traces[:, MODELS.index(a)] - traces[:, MODELS.index(b)]
        np.testing.assert_allclose(gain.mean(), float(r['gain_pp']), rtol=0, atol=1e-13)
        rows.append(dict(contrast=a+b, gain_pp=r['gain_pp'], lo=r['lo'], hi=r['hi'],
                         source_equal_pp=np.mean([gain[src == g].mean() for g in sorted(set(src))]),
                         without_tencent_cbs_pp=gain[src != 'Tencent CBS'].mean()))
    check([r['contrast'] for r in rows] == PAIRS, 'unmatched comparisons')
    return rows


def run(path, author_path, out, jobs):
    check(not out.exists() or not any(out.iterdir()), 'choose an empty output directory')
    data = load_dev(path)
    matrix(author_path)
    fields = ('fold', 'source')
    tasks = [(path, author_path, field, group) for field in fields for group in sorted(set(data[field]))]
    check(len(tasks) == 15, 'unexpected partition')
    acts = {key: np.full((len(data['fold']), len(MODELS)), -1, dtype=int) for key in fields}
    logs = {key: [] for key in fields}
    with ProcessPoolExecutor(max_workers=min(jobs, len(tasks))) as pool:
        for field, held, predictions, notes in pool.map(fit, tasks):
            check((acts[field][held] == -1).all(), 'duplicate prediction')
            acts[field][held] = predictions
            logs[field].extend(notes)
    for field, chosen in acts.items():
        check((chosen >= 0).all(), 'missing predictions')
        previous(field, data, chosen)
        folder = out if field == 'fold' else out/'source'
        folder.mkdir(parents=True, exist_ok=True)
        print(field)
        evaluate(folder, data, MODELS, PAIRS, chosen)
        if field == 'source':
            for name in ('summary.csv', 'contrasts.csv'):
                write(folder/name, [r for r in read(folder/name) if not r['scope'].startswith('fold_')])
        write(folder/'fits.csv', logs[field])
        write(folder/'effects.csv', effects(folder, data, chosen))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--matrix', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--jobs', type=int, default=15)
    args = cli.parse_args()
    run(args.input, args.matrix, args.out, args.jobs)
