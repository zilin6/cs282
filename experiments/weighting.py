"""B6. Separate the direction, step size and capacity effects of FIFO weighting."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from direction import fit_step, softmin, temperature, transform
from residual_cv import ROOT, check, interval, scopes, write
from strength import choose, evaluate, load_dev, search

MODELS = 'APGWDUHVF'
PAIRS = 'PF PD UF PU DF PG WD PW GD UH VF UV HF'.split()


def weight_targets(pp, c, ratio):
    """Factor w into its capacity-group mean and within-group relative weight.

    All arrays belong to the current fitting set. Absent factors in all-zero
    rows can be set to one, because the corresponding cost vectors are zero.
    """
    peak = pp.max(axis=1)
    ok = peak > 0
    w = np.divide(c.max(axis=1), peak, out=np.ones_like(peak), where=ok)
    check(np.isfinite(w).all() and (w > 0).all(), 'invalid multiplier')
    np.testing.assert_allclose(c, pp * w[:, None], rtol=1e-9, atol=2e-14)
    group = np.ones_like(w)
    for r in np.unique(ratio):
        member = ratio == r
        observed = member & ok
        if observed.any():
            group[member] = w[observed].mean()
    return (pp, pp * group[:, None], c / group[:, None], c), w, ok, group


def gradient_shares(x, s, ratio, targets, w, ok, group, outer):
    """Sum norms before contributions of opposite sign can cancel."""
    z, _ = transform(x, x[:1])
    tau = temperature(s)
    q = softmin(s, tau)
    znorm = np.linalg.norm(z, axis=1)
    rows = []
    for name, t in zip('PGWD', targets):
        term = q * (t - (q * t).sum(axis=1, keepdims=True))
        mass = znorm * np.linalg.norm(term, axis=1)
        for r in sorted(set(ratio)):
            keep = ratio == r
            good = keep & ok
            rows.append(dict(fold=outer, direction=name, ratio=r, n=keep.sum(),
                             nonzero=good.sum(), mean_weight=group[keep][0],
                             weight_share=w[good].sum()/w[ok].sum(),
                             gradient_norm_share=mass[keep].sum()/mass.sum()))
    return rows


def fit_outer(task):
    path, outer = task
    data = load_dev(path)
    folds = data['fold']
    tr, va = folds != outer, folds == outer
    x, s, pp, c = (data[k] for k in ('x', 'risk', 'pp', 'c'))
    check(tr.sum() == 5256 and va.sum() == 1314, 'unexpected fold')
    params = []
    # Relearn both endpoints from their own inner out-of-fold decisions.
    # No inner fitting or step search is needed for the crossed controls.
    for name in 'PF':
        inner = np.full_like(s, np.nan)
        for j in sorted(set(folds[tr])):
            fit = tr & (folds != j)
            valid = folds == j
            check(fit.sum() == 3942 and not ((fit | valid) & va).any(), 'inner overlap')
            inner[valid] = fit_step(name, x[fit], s[fit], c[fit], pp[fit], x[valid])
        check(np.isfinite(inner[tr]).all() and np.isnan(inner[va]).all(), 'incomplete inner fit')
        selected, _ = search(s[tr], inner[tr], c[tr], pp[tr])
        params.append(selected['P'])

    ratio = data['ratio'][tr]
    targets, w, ok, group = weight_targets(pp[tr], c[tr], ratio)
    shares = gradient_shares(x[tr], s[tr], ratio, targets, w, ok, group, outer)
    # The P branch takes its supplied loss without further modification.
    pred = [fit_step('P', x[tr], s[tr], c[tr], t, x[va]) for t in targets]
    decisions = [s[va].argmin(1)]
    for alpha in params:
        decisions.extend(choose(s[va], h, alpha) for h in pred)
    return va, np.column_stack(decisions), shares, dict(fold=outer, alpha_P=params[0], alpha_F=params[1])


def decompose(loss):
    """Symmetric path averages in actual hard-decision regret, context by context."""
    def d(pair):
        return loss[pair[0]] - loss[pair[1]]
    cap_p = (d('PG') + d('WD')) / 2
    cap_f = (d('UH') + d('VF')) / 2
    within_p = (d('PW') + d('GD')) / 2
    within_f = (d('UV') + d('HF')) / 2
    effects = dict(total=d('PF'), direction=(d('PD') + d('UF'))/2, step=(d('PU') + d('DF'))/2,
                   capacity=(cap_p+cap_f)/2, within=(within_p+within_f)/2,
                   direction_at_P=d('PD'), direction_at_F=d('UF'),
                   capacity_at_P=cap_p, capacity_at_F=cap_f,
                   within_at_P=within_p, within_at_F=within_f)
    for a, b, delta in [(cap_p, within_p, d('PD')), (cap_f, within_f, d('UF')),
                        (effects['direction'], effects['step'], d('PF'))]:
        np.testing.assert_allclose(a+b, delta, atol=1e-13, rtol=1e-12)
    return effects


def summarize(out, data, loss):
    effects = decompose(loss)
    values = np.column_stack(list(effects.values()))
    rows = []
    for scope, idx, ncap in scopes(data['fold'], data['source'], data['ratio']):
        g = values[idx].reshape(-1, ncap, values.shape[1]).mean(1)
        ci = interval(g) if scope == 'all' else None
        for k, key in enumerate(effects):
            rows.append(dict(scope=scope, metric=key, gain_pp=g[:, k].mean(),
                             lo=ci[0, k] if ci is not None else '',
                             hi=ci[1, k] if ci is not None else ''))
    write(out/'effects.csv', rows)
    delta = effects['total']
    high = loss['A'] >= 1.
    tail = abs(delta) >= 1.
    trace = delta.reshape(-1, 2).mean(1)
    top = np.argsort(-abs(trace), kind='stable')[:10]
    drop = np.repeat(np.isin(np.arange(len(trace)), top), 2)
    sensitivity = []
    for name, mask in [('all', np.ones(len(high), bool)), ('A_ge_1', high), ('A_lt_1', ~high),
                       ('abs_delta_ge_1', tail), ('abs_delta_lt_1', ~tail),
                       ('top10_traces', drop), ('without_top10_traces', ~drop)]:
        a = delta[mask]
        sensitivity.append(dict(subset=name, contexts=len(a), better=(a>0).sum(), worse=(a<0).sum(),
                                mean_pp=a.mean(), contribution_pp=a.sum()/len(delta),
                                saved_sum_pp=a[a>0].sum(), lost_sum_pp=-a[a<0].sum()))
    write(out/'sensitivity.csv', sensitivity)


def check_endpoints(data, act, steps):
    with (ROOT/'reports/direction/oof.csv').open() as fp:
        ref = list(csv.DictReader(fp))
    for key in ('trace_id', 'ratio'):
        np.testing.assert_array_equal(data[key], [r[key] for r in ref])
    for key in 'APF':
        np.testing.assert_array_equal(act[:, MODELS.index(key)], [int(r[key+'_action']) for r in ref])
    with (ROOT/'reports/direction/selection.csv').open() as fp:
        old = {(int(r['fold']), r['model']): float(r['alpha']) for r in csv.DictReader(fp)}
    for row in steps:
        for name in 'PF':
            np.testing.assert_allclose(row['alpha_'+name], old[row['fold'], name], atol=1e-12, rtol=0)


def run(path, out, jobs):
    data = load_dev(path)
    out.mkdir(parents=True, exist_ok=True)
    check(not (out/'oof.csv').exists(), 'use a fresh output directory')
    acts = np.full((len(data['fold']), len(MODELS)), -1, dtype=int)
    shares, steps = [], []
    with ProcessPoolExecutor(max_workers=min(5, jobs)) as pool:
        for va, decisions, detail, params in pool.map(fit_outer, [(path, i) for i in range(1, 6)]):
            acts[va] = decisions
            shares.extend(detail)
            steps.append(params)
    check((acts >= 0).all(), 'incomplete predictions')
    check_endpoints(data, acts, steps)
    write(out/'selection.csv', steps)
    write(out/'gradient.csv', shares)
    evaluate(out, data, MODELS, PAIRS, acts)
    loss = dict(zip(MODELS, np.take_along_axis(data['pp'], acts, axis=1).T))
    summarize(out, data, loss)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--jobs', type=int, default=5)
    args = cli.parse_args()
    run(args.input, args.out, args.jobs)
