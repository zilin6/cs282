"""B9. Weighted least squares on cost differences around frozen S4-FIFO scores."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from capacity import read
from direction import fit_step, softmin, temperature, transform
from residual_cv import ROOT, center, check, interval, write
from strength import choose, evaluate, load_dev, search

MODELS = 'AQFGUEW'
RIDGE = 'UEW'
PAIRS = 'UW UE EW AU AE AW'.split()
OWN_PAIRS = PAIRS + 'QG QU GW FG FW AQ AF AG'.split()


def metric(model, q):
    """Return J applied to an n x k array and the row-wise trace of J."""
    n, k = q.shape
    t = (q*(1-q)).sum(axis=1)
    if model == 'U':
        return lambda r: center(r)/k, np.full(n, (k-1)/k)
    if model == 'E':
        return lambda r: center(r)*(t[:, None]/(k-1)), t
    check(model == 'W', 'unknown loss')
    return lambda r: q*(r-(q*r).sum(axis=1, keepdims=True)), t


def solve(z, target, q, model):
    """Ridge solution via matrix-free Hessian products. No validation labels."""
    n, d = z.shape
    k = target.shape[1]
    apply_j, trace = metric(model, q)
    lam = float(np.square(z).sum(axis=1)@trace / (n*d*(k-1)))
    check(np.isfinite(lam) and lam > 0, 'zero data curvature')
    rhs = z.T@apply_j(target)/n

    def matvec(v):
        w = v.reshape(d, k)
        return (z.T@apply_j(z@w)/n + lam*w).ravel()

    iters = []
    op = LinearOperator((d*k, d*k), matvec=matvec, dtype=np.float64)
    coef, state = cg(op, rhs.ravel(), rtol=1e-12, atol=0., maxiter=1000,
                     callback=lambda _: iters.append(1))
    err = np.linalg.norm(matvec(coef)-rhs.ravel()) / max(1e-30, np.linalg.norm(rhs))
    check(state == 0 and err < 1e-10, 'ridge solve did not converge')
    return coef.reshape(d, k), rhs, dict(penalty=lam, iterations=len(iters), kkt=err)


def calibrate(z, w, tau):
    rms = np.sqrt(np.square(z@w).sum()/len(z))
    return (w*(tau/rms) if rms else np.zeros_like(w)), rms


def fit(x, s, c, other):
    """Build all corrections in one training split, then predict new contexts."""
    z, v = transform(x, other)
    tau = temperature(s)
    q = softmin(s, tau)
    unit, raw, diag = {}, {}, {}
    for name in RIDGE:
        w, g, numerical = solve(z, c-s, q, name)
        coef, rms = calibrate(z, w, tau)
        unit[name], raw[name] = v@coef, v@w
        diag[name] = dict(**numerical, raw_rms=rms, tau=tau)
        if name in 'UW':
            unit['Q' if name == 'U' else 'G'] = v@calibrate(z, g, tau)[0]
    # Use B5's expression for the exact tie-breaking conventions at inner crossings.
    old = fit_step('Q', x, s, c, c, other)
    np.testing.assert_allclose(unit['Q'], old, atol=1e-13, rtol=1e-11)
    unit['Q'] = old
    unit['F'] = fit_step('F', x, s, c, c, other)
    return unit, raw, diag


def run_fold(job):
    path, outer = job
    data = load_dev(path)
    s, x, c, pp, fold = (data[k] for k in ('risk', 'x', 'c', 'pp', 'fold'))
    va = fold == outer
    tr = ~va
    check(va.sum() == 1314 and tr.sum() == 5256, 'incorrect fold')
    predictions = {m: np.full_like(s, np.nan) for m in MODELS[1:]}
    numerical = []
    for j in sorted(set(fold[tr])):
        fit_mask, valid = tr & (fold != j), fold == j
        check(fit_mask.sum() == 3942 and not ((fit_mask | valid) & va).any(), 'inner overlap')
        held, _, diag = fit(x[fit_mask], s[fit_mask], c[fit_mask], x[valid])
        for m, h in held.items():
            predictions[m][valid] = h
        numerical.extend(dict(outer=outer, omitted=j, model=m, **r) for m, r in diag.items())
    for a in predictions.values():
        check(np.isfinite(a[tr]).all() and np.isnan(a[va]).all(), 'invalid inner predictions')
    pred, raw, diag = fit(x[tr], s[tr], c[tr], x[va])
    numerical.extend(dict(outer=outer, omitted=0, model=m, **r) for m, r in diag.items())
    selection = []
    alpha = {}
    for model in [*MODELS[1:], 'shared']:
        keys = 'UW' if model == 'shared' else model
        h = np.vstack([predictions[k][tr] for k in keys])
        ss, cc, rr = (np.tile(a[tr], (len(keys), 1)) for a in (s, c, pp))
        selected, stats = search(ss, h, cc, rr)
        alpha[model] = selected['P']
        selection.append(dict(fold=outer, model=model, alpha=selected['P'],
                              inner_gain_pp=stats['pooled_gain'],
                              lambda_outer=diag[model]['penalty'] if model in RIDGE else '',
                              candidates=stats['candidates']))
    return va, pred, raw, alpha, selection, numerical, temperature(s[tr])


def errors(scores, c, s, q):
    error = scores-c
    top = np.argsort(s, axis=1, kind='stable')[:, :2]
    gap = np.diff(np.take_along_axis(error, top, axis=1), axis=1)[:, 0]
    return dict(centered=np.square(center(error)).mean(1),
                closest_two=gap**2,
                local=(q*np.square(error-(q*error).sum(1, keepdims=True))).sum(1))


def diagnostics(out, data, scores, q):
    s, c, pp = (data[k] for k in ('risk', 'c', 'pp'))
    records = []
    margins = []
    for setting, estimates in scores.items():
        losses = {name: errors(a, c, s, q) for name, a in estimates.items()}
        for key in losses['A']:
            for name, item in losses.items():
                records.append(dict(setting=setting, metric=key, model=name, mse=item[key].mean(),
                                    reduction_vs_A=1-item[key].sum()/losses['A'][key].sum()))
            delta = losses['U'][key]-losses['W'][key]
            lo, hi = interval(delta.reshape(-1, 2).mean(1)[:, None])[:, 0]
            margins.append(dict(setting=setting, metric=key, U_minus_W=delta.mean(), lo=lo, hi=hi))
    write(out/'errors.csv', records)
    write(out/'error_differences.csv', margins)
    ranking = np.argsort(s, axis=1, kind='stable')
    rank = np.argmax(np.take_along_axis(pp == 0, ranking, axis=1), axis=1)+1
    high = pp[np.arange(len(s)), s.argmin(1)] >= 1.
    optimum_mass = (q*(pp == 0)).sum(1)
    rows = []
    for group, keep in [('all', np.ones(len(s), bool)), ('baseline_ge_1', high),
                        ('baseline_lt_1', ~high)]:
        rows.append(dict(group=group, n=keep.sum(), rank1=(rank[keep] == 1).sum(),
                         rank2=(rank[keep] == 2).sum(), rank3plus=(rank[keep] > 2).sum(),
                         median_optimal_mass=np.median(optimum_mass[keep])))
    write(out/'rank.csv', rows)


def run(path, out, jobs):
    check(not out.exists() or not any(out.iterdir()), 'use empty output directory')
    data = load_dev(path)
    s = data['risk']
    q = np.empty_like(s)
    shared, unit = ({m: s.copy() for m in 'A'+RIDGE} for _ in range(2))
    raw = {m: s.copy() for m in 'A'+RIDGE}
    own = np.full((len(s), len(MODELS)), -1, dtype=int)
    own[:, 0] = s.argmin(1)
    selection, diagnostics_rows = [], []
    with ProcessPoolExecutor(max_workers=min(jobs, 5)) as pool:
        for va, pred, initial, alpha, rows, diag, tau in pool.map(
                run_fold, [(path, i) for i in range(1, 6)]):
            q[va] = softmin(s[va], tau)
            for name, h in pred.items():
                own[va, MODELS.index(name)] = choose(s[va], h, alpha[name])
                if name in RIDGE:
                    unit[name][va] += h
                    shared[name][va] += alpha['shared']*h
                    raw[name][va] += initial[name]
            selection.extend(rows)
            diagnostics_rows.extend(diag)
    check((own >= 0).all(), 'incomplete actions')
    ref = read(ROOT/'reports/direction/oof.csv')
    for key in ('trace_id', 'ratio', 'fold'):
        np.testing.assert_array_equal(data[key].astype(str), [r[key] for r in ref])
    for m in 'AQF':
        np.testing.assert_array_equal(own[:, MODELS.index(m)], [int(r[m+'_action']) for r in ref])
    old = {(int(r['fold']), r['model']): float(r['alpha']) for r in read(ROOT/'reports/direction/selection.csv')}
    for row in selection:
        if row['model'] in 'QF':
            np.testing.assert_allclose(row['alpha'], old[row['fold'], row['model']], atol=1e-12, rtol=0)
    (out/'individual').mkdir(parents=True)
    (out/'unit').mkdir()
    write(out/'selection.csv', selection)
    write(out/'solver.csv', diagnostics_rows)
    for folder, est in [(out, shared), (out/'unit', unit)]:
        action = np.column_stack([a.argmin(1) for a in est.values()])
        evaluate(folder, data, 'A'+RIDGE, PAIRS, action)
    evaluate(out/'individual', data, MODELS, OWN_PAIRS, own)
    diagnostics(out, data, {'shared': shared, 'raw': raw}, q)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=5)
    args = parser.parse_args()
    run(args.input, args.out, args.jobs)
