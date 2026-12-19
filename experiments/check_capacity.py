"""Audit B8 from frozen development inputs, the B5 shared steps and public ledgers."""
import argparse
import json
from pathlib import Path

import numpy as np

from strength import load_dev
from verify_decisions import ROOT, read, require

UNITS = (('FIFO', 'c', 'CBF'), ('pp', 'pp', 'KLP'))
MODELS = 'ACBFKLP'


def grouped_targets(cost, ratio, train):
    """Estimate both conditional means using training rows only, with explicit loops."""
    y = cost.argmin(1)
    u = cost - cost.mean(1, keepdims=True)
    global_mean = u[train].mean(0)
    classes, cells = {}, {}
    for label in np.unique(y[train]):
        group = train & (y == label)
        classes[label] = u[group].mean(0)
        for size in np.unique(ratio[group]):
            cells[label, size] = u[group & (ratio == size)].mean(0)

    by_class, by_cell = np.empty_like(u), np.empty_like(u)
    missing_class = missing_cell = 0
    for i, (label, size) in enumerate(zip(y, ratio)):
        key = (label, size)
        by_class[i] = classes.get(label, global_mean)
        by_cell[i] = cells.get(key, by_class[i])
        if not train[i]:
            missing_class += label not in classes
            missing_cell += key not in cells

    def sse(diff):
        return float(np.vdot(diff, diff))

    stats = dict(train_class_sse=sse((u-by_class)[train]),
                 train_between_sse=sse((by_class-by_cell)[train]),
                 train_cell_sse=sse((u-by_cell)[train]),
                 held_class_sse=sse((u-by_class)[~train]),
                 held_cell_sse=sse((u-by_cell)[~train]),
                 missing_class=missing_class, missing_cell=missing_cell)
    np.testing.assert_allclose(stats['train_class_sse'],
                               stats['train_between_sse'] + stats['train_cell_sse'],
                               rtol=1e-12, atol=1e-12)
    return (by_class[train], by_cell[train], u[train]), stats


def projection(x, risk, train):
    """Build a train-calibrated one-step predictor using full softmax Jacobians."""
    size = int(train.sum())
    mu = x[train].mean(0)
    sd = np.sqrt(np.mean((x[train] - mu)**2, axis=0))
    v = (x - mu) / np.where(sd < 1e-12, 1., sd)
    v /= np.sqrt(np.maximum(x.shape[1], np.einsum('ij,ij->i', v, v)))[:, None]
    v -= v[train].mean(0)
    z = v[train]
    scores = risk[train]
    gap = np.diff(np.sort(scores, axis=1)[:, :2], axis=1).ravel()
    tau = np.median(gap[gap > 0])
    require(tau > 0 and np.isfinite(tau), 'invalid temperature')
    logits = -scores / tau
    q = np.exp(logits - np.logaddexp.reduce(logits, axis=1)[:, None])
    jac = np.einsum('ij,ik->ijk', -q, q)
    idx = np.arange(scores.shape[1])
    jac[:, idx, idx] += q
    np.testing.assert_allclose(jac.sum(axis=2), 0., atol=1e-13, rtol=0)

    def project(target):
        # Centering each target leaves this product unchanged because J 1 = 0.
        out = np.einsum('nij,nj->ni', jac, target)
        direction = z.T @ out / (tau * size)
        norm = np.linalg.norm(z @ direction) / np.sqrt(size)
        require(norm > 0 and np.isfinite(norm), 'degenerate fitted direction')
        calibrated = direction * (tau / norm)
        np.testing.assert_allclose(np.linalg.norm(z @ calibrated)/np.sqrt(size), tau,
                                   atol=1e-13, rtol=0)
        return v[~train] @ calibrated

    return project


def check_ledger(path, data, actions, names):
    rows = read(path)
    for key in ('trace_id', 'source', 'ratio', 'fold'):
        np.testing.assert_array_equal(data[key].astype(str), [r[key] for r in rows])
    for k in names:
        chosen = actions[k]
        require(np.all((chosen >= 0) & (chosen < 18)), f'missing action for {k}')
        np.testing.assert_array_equal(chosen, [int(r[k+'_action']) for r in rows],
                                      err_msg=f'{path} {k}')
        costs = data['pp'][np.arange(len(rows)), chosen]
        np.testing.assert_allclose(costs, [float(r[k+'_pp']) for r in rows],
                                   rtol=0, atol=1e-12, err_msg=f'{path} {k}')


def run(path, report):
    data = load_dev(path)
    s, fold = data['risk'], data['fold']
    require(s.shape == (6570, 18) and data['x'].shape == (6570, 73), 'wrong dimensions')
    np.testing.assert_array_equal(data['c'].argmin(1), data['pp'].argmin(1))
    base = ROOT / 'supervision'
    steps = read(base / 'selection.csv')
    variation = read(report / 'variation.csv')
    alpha = {(int(r['fold']), r['pair']): float(r['alpha']) for r in steps}
    stats = {(int(r['fold']), r['unit']): r for r in variation}
    require(len(stats) == len(variation) == len(alpha) == len(steps) == 10,
            'missing or repeated fold/unit records')
    actions = {mode: {k: np.full(len(s), -1, dtype=int) for k in MODELS}
               for mode in ('shared', 'unit')}
    for plan in actions.values():
        plan['A'] = s.argmin(1)
    errors, relative = [], []
    for j in range(1, 6):
        train, held = fold != j, fold == j
        require(train.sum() == 5256 and held.sum() == 1314, 'unexpected split')
        project = projection(data['x'], s, train)
        for unit, field, names in UNITS:
            targets, calculated = grouped_targets(data[field], data['ratio'], train)
            for k, value in calculated.items():
                reported = stats[j, unit][k]
                if k.startswith('missing_'):
                    require(int(reported) == value, f'{j} {unit} {k} mismatch')
                else:
                    diff = abs(float(reported) - value)
                    errors.append(diff)
                    relative.append(diff / max(1., abs(value)))
                    np.testing.assert_allclose(float(reported), value, rtol=1e-12, atol=1e-12,
                                               err_msg=f'{j} {unit} {k}')
            step = alpha[j, names[0]+names[2]]
            require(0 <= step <= 1, 'invalid shared step')
            for key, target in zip(names, targets):
                correction = project(target)
                actions['shared'][key][held] = (s[held] + step * correction).argmin(1)
                actions['unit'][key][held] = (s[held] + correction).argmin(1)
    for mode, ledger in [('shared', 'oof.csv'), ('unit', 'unit/oof.csv')]:
        check_ledger(report / ledger, data, actions[mode], MODELS)
        check_ledger(base / ledger, data, actions[mode], 'ACFKP')
    result = dict(settings=list(actions), actions_checked_per_setting=len(s)*len(MODELS),
                  old_actions_checked_per_setting=len(s)*5, shared_steps_used=len(steps),
                  reconstructed_directions=5*(len(MODELS)-1), checked_variation_rows=len(stats),
                  max_abs_sse_error=max(errors), max_scaled_sse_error=max(relative))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--report', type=Path, default=ROOT / 'capacity')
    args = cli.parse_args()
    run(args.input, args.report)
