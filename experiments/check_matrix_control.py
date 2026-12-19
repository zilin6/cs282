"""B12 independent audit with shared dense Cholesky factors for all label variants."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from check_local_ridge import require, table
from strength import load_dev

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT/'reports'
MATRIX = Path('upstream/hf-s4fifo/cost_matrix.npy')


def load_matrix(path):
    checksums = {file: sha for sha, file in (line.split() for line in
                 (ROOT/'references/model.sha256').read_text().splitlines() if line.strip())}
    require(hashlib.sha256(path.read_bytes()).hexdigest() == checksums[str(MATRIX)],
            'unexpected published cost matrix')
    matrix = np.load(path, allow_pickle=False)
    require(matrix.shape == (18, 18) and np.isfinite(matrix).all(), 'invalid cost matrix')
    return matrix


def target_tables(c, ratio, matrix):
    y = c.argmin(1)
    coarse, fine = np.empty_like(c), np.empty_like(c)
    for j in np.unique(y):
        same = y == j
        coarse[same] = c[same].mean(0)
        for g in np.unique(ratio[same]):
            cell = same & (ratio == g)
            fine[cell] = c[cell].mean(0)
    # M and V use only class indices and the checked author file.
    return matrix[:, y].T, coarse, c, fine, np.zeros_like(c)


def solve_many(z, q, residual, local):
    """One dense factorization per metric. The last axis indexes the targets."""
    n, d = z.shape
    _, k, count = residual.shape
    norm2 = np.einsum('ij,ij->i', z, z)
    if local:
        # Block j of the diagonal uses Z' diag(q_j) Z. Subtract the Gram
        # matrix of rows q_i (x) z_i to account for weighted row centering.
        design = (q[:, :, None]*z[:, None, :]).reshape(n, k*d)
        gram = -(design.T @ design)
        for j in range(k):
            sl = slice(j*d, (j+1)*d)
            gram[sl, sl] += z.T @ (q[:, j, None]*z)
        curvature = np.sum(q*(1-q), axis=1) @ norm2
        np.testing.assert_allclose(np.trace(gram), curvature, rtol=1e-11)
        jac = -q[:, :, None]*q[:, None, :]
        diag = np.arange(k)
        jac[:, diag, diag] = q*(1-q)
        def apply(a):
            return np.einsum('nkj,njm->nkm', jac, a)
    else:
        # Uniform loss has one scalar action curvature on the centered subspace.
        gram = (z.T @ z)/k
        curvature = norm2.sum()*(k-1)/k
        def apply(a):
            return (a-a.mean(1, keepdims=True))/k

    ridge = curvature/(d*(k-1))  # n * lambda for sum-form normal equations
    gram.flat[::len(gram)+1] += ridge
    factor = cho_factor(gram)
    def rhs(a):
        return (z.T @ apply(a).reshape(n, k*count)).reshape(d, k, count)
    b = rhs(residual)
    if local:
        block = b.transpose(1, 0, 2).reshape(k*d, count)
        w = cho_solve(factor, block).reshape(k, d, count).transpose(1, 0, 2)
    else:
        w = cho_solve(factor, b.reshape(d, k*count)).reshape(d, k, count)
    fitted = (z @ w.reshape(d, k*count)).reshape(n, k, count)
    kkt = rhs(fitted-residual) + ridge*w
    error = np.linalg.norm(kkt, axis=(0, 1))/np.linalg.norm(b, axis=(0, 1))
    require(np.max(error) < 1e-10, 'inaccurate normal equations')
    return w, np.sqrt((fitted**2).sum(axis=(0, 1))/n), float(error.max())


def predict(data, held, matrix):
    tr = ~held
    require(np.array_equal(held[::2], held[1::2]) and tr.any() and held.any(), 'bad split')
    x, s, c = (data[k][tr] for k in ('x', 'risk', 'c'))
    scale = x.std(0)
    transformed = (data['x']-x.mean(0))/np.where(scale < 1e-12, 1., scale)
    transformed /= np.sqrt(np.maximum(x.shape[1], (transformed**2).sum(1, keepdims=True)))
    transformed -= transformed[tr].mean(0)
    z, v = transformed[tr], transformed[held]
    gaps = np.diff(np.partition(s, 1, axis=1)[:, :2], axis=1).ravel()
    tau = np.quantile(gaps[gaps > 0], .5)
    q = np.exp((s.min(1, keepdims=True)-s)/tau)
    q /= q.sum(1, keepdims=True)
    residual = np.stack(target_tables(c, data['ratio'][tr], matrix), axis=2)-s[:, :, None]
    frozen = data['risk'][held]
    actions, errors, calibration = {'A': frozen.argmin(1)}, [], []
    for keys, local in [('MDU', False), ('VCWBZ', True)]:
        w, rms, err = solve_many(z, q, residual[:, :, :len(keys)], local)
        errors.append(err)
        require((rms > 0).all(), 'empty correction')
        for j, key in enumerate(keys):
            adjusted = w[:, :, j]*(tau/rms[j])
            calibration.append(abs(np.linalg.norm(z @ adjusted)/np.sqrt(len(z))-tau))
            actions[key] = (frozen + v @ adjusted).argmin(1)
    require(max(calibration) < 1e-12, 'bad RMS calibration')
    return held, actions, max(errors), float(max(calibration))


def verify_rows(data, pred, folder, keys):
    rows = table(folder/'oof.csv')
    for key in ('trace_id', 'source', 'fold', 'ratio'):
        np.testing.assert_array_equal(data[key].astype(str), [r[key] for r in rows])
    idx = np.arange(len(rows))
    for key in keys:
        np.testing.assert_array_equal(pred[key], [int(r[key+'_action']) for r in rows])
        np.testing.assert_allclose(data['pp'][idx, pred[key]], [float(r[key+'_pp']) for r in rows],
                                   rtol=0, atol=1e-13)
    return len(rows)*len(keys)


def run(path, matrix_path, report, jobs):
    data, matrix = load_dev(path), load_matrix(matrix_path)
    # Diagnostic only. Never recover training targets from the stored residual.
    delta = data['c'] - data['d'] - matrix[:, data['c'].argmin(1)].T
    matrix_error = float(np.abs(delta-delta.mean(1, keepdims=True)).max())
    require(matrix_error < 1e-12, 'matrix orientation or residual mismatch')
    errors, calibration, checks = [], [], {}
    for field, count, folder in [('fold', 5, report), ('source', 10, report/'source')]:
        groups = np.unique(data[field])
        require(len(groups) == count, 'unexpected split count')
        pred = {k: np.full(len(data[field]), -1, dtype=int) for k in 'AMDUVCWBZ'}
        with ThreadPoolExecutor(max_workers=min(jobs, count)) as pool:
            futures = [pool.submit(predict, data, data[field] == g, matrix) for g in groups]
            for result in futures:
                held, actions, kkt, rms = result.result()
                require((pred['A'][held] < 0).all(), 'duplicate prediction')
                for k, a in actions.items():
                    pred[k][held] = a
                errors.append(kkt)
                calibration.append(rms)
        require(all((v >= 0).all() for v in pred.values()), 'missing predictions')
        checks['B12_'+field] = verify_rows(data, pred, folder, 'AMDUVCW')
        if field == 'fold':
            checks['B9_unit'] = verify_rows(data, pred, REPORTS/'local_ridge/unit', 'AUW')
            checks['B10_unit'] = verify_rows(data, pred, REPORTS/'ridge_supervision', 'AZBCW')
        else:
            checks['B11_unit'] = verify_rows(data, pred, REPORTS/'source_transfer', 'AUCBW')
    summary = dict(training_sets=len(errors), dense_factorizations=2*len(errors),
                   checked_decisions=checks, max_abs_centered_matrix_error=matrix_error,
                   max_relative_normal_equation_error=max(errors), max_abs_rms_error=max(calibration))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--matrix', type=Path, default=ROOT/MATRIX)
    cli.add_argument('--report', type=Path, default=REPORTS/'matrix_control')
    cli.add_argument('--jobs', type=int, default=5)
    args = cli.parse_args()
    run(args.input, args.matrix, args.report, args.jobs)
