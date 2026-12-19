"""Independent B5 audit: explicit softmax Jacobians and every line intersection."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from check_strength import exhaustive, table
from strength import load_dev

DEFAULT = Path(__file__).resolve().parents[1] / 'reports' / 'direction'
KEYS = 'QFPK'


def require(value, message):
    if not value:
        raise ValueError(message)


def recalculate(data, tr, va):
    """Compute all four unit corrections with a shared train-only transformation."""
    require(not np.any(tr & va), 'fold overlap')
    x = data['x'][tr]
    s, c, pp = (data[k][tr] for k in ('risk', 'c', 'pp'))
    n, actions = s.shape
    require(x.shape[1] == 73 and actions == 18, 'unexpected dimensions')
    mean = x.mean(0)
    sd = np.sqrt(np.mean((x - mean)**2, axis=0))
    sd = np.where(sd < 1e-12, 1., sd)
    combined = (np.concatenate([x, data['x'][va]]) - mean) / sd
    radii = np.sqrt(np.maximum(73., np.einsum('ij,ij->i', combined, combined)))
    bounded = combined / radii[:, None]
    bounded -= bounded[:n].mean(0)
    z = bounded[:n]
    top = np.partition(s, 1, axis=1)[:, :2]
    gap = top[:, 1] - top[:, 0]
    tau = float(np.quantile(gap[gap > 0], .5))
    require(tau > 0 and np.isfinite(tau), 'invalid temperature')

    # Softmax Jacobian for logits -s/tau. Multiplying by loss and dividing
    # by tau gives the negative derivative with respect to the adjusted risks.
    logits = -s / tau
    q = np.exp(logits - np.logaddexp.reduce(logits, axis=1)[:, None])
    np.testing.assert_allclose(q.sum(1), 1., atol=2e-13, rtol=0)
    jac = -np.einsum('ij,ik->ijk', q, q)
    k = np.arange(actions)
    jac[:, k, k] += q
    y = c.argmin(1)
    compressed = np.empty_like(pp)
    for label in np.unique(y):
        compressed[y == label] = pp[y == label].mean(0)
    losses = np.stack([c, pp, compressed], axis=2)
    grad = np.einsum('nij,njk->nik', jac, losses) / tau
    projection = np.eye(actions) - np.ones((actions, actions)) / actions
    outputs = [(c-s) @ projection, *np.moveaxis(grad, 2, 0)]
    directions, scale_errors = {}, []
    for label, output in zip(KEYS, outputs):
        raw = z.T @ output / n
        train_shift = z @ raw
        rms = math.sqrt(float(np.mean(np.sum(train_shift**2, axis=1))))
        require(np.isfinite(rms), 'invalid scale')
        factor = tau / rms if rms else 0.
        calibrated = train_shift * factor
        scale_errors.append(abs(np.linalg.norm(calibrated) / math.sqrt(n) - (tau if rms else 0.)))
        directions[label] = (bounded[n:] @ raw) * factor
    return directions, tau, float(max(scale_errors))


def audit(path, report):
    data = load_dev(path)
    rows = table(report/'oof.csv')
    logs = table(report/'selection.csv')
    selections = {(int(r['fold']), r['model']): r for r in logs}
    reach = {r['model']: r for r in table(report/'reach.csv')}
    require(len(logs) == len(selections) == 20 and set(reach) == set(KEYS), 'incomplete results')
    for field in ('trace_id', 'source', 'ratio', 'fold'):
        np.testing.assert_array_equal(data[field].astype(str), [r[field] for r in rows])
    s, c, pp, fold = (data[k] for k in ('risk', 'c', 'pp', 'fold'))
    idx = np.arange(len(s))
    a0 = s.argmin(1)
    baseline = pp[idx, a0]
    high = baseline >= 1.
    actions = {name: np.full(len(s), -1, dtype=int) for name in KEYS}
    actions['A'] = a0
    units = {name: np.full_like(s, np.nan) for name in KEYS}
    scales, temps, optima, diagnostics = [], [], [], []
    all_probes = 0
    for i in range(1, 6):
        tr, va = fold != i, fold == i
        require(tr.sum() == 5256 and va.sum() == 1314, 'wrong outer split')
        inner = {name: np.full_like(s, np.nan) for name in KEYS}
        for j in range(1, 6):
            if i == j:
                continue
            fit, held = tr & (fold != j), fold == j
            require(fit.sum() == 3942 and held.sum() == 1314 and not np.any(va & (fit | held)),
                    'wrong inner split')
            steps, _, scale = recalculate(data, fit, held)
            scales.append(scale)
            for name in KEYS:
                inner[name][held] = steps[name]
        outer, tau, scale = recalculate(data, tr, va)
        scales.append(scale)
        for name in KEYS:
            row = selections[i, name]
            alpha = float(row['alpha'])
            require(0 <= alpha <= 1, 'strength out of range')
            temps.append(abs(tau - float(row['outer_train_tau'])))
            inside = inner[name][tr]
            require(np.isfinite(inside).all() and np.isnan(inner[name][va]).all(), 'invalid inner predictions')
            best, _, count, probes = exhaustive(s[tr], inside, c[tr], pp[tr])
            all_probes += probes
            require(count == int(row['inner_reachable']), 'reachable count mismatch')
            selected = (s[tr] + alpha * inside).argmin(1)
            cost = math.fsum(pp[np.flatnonzero(tr), selected]) / tr.sum()
            gain = baseline[tr].mean() - best[1]
            optima.extend([abs(cost - best[1]), abs(gain - float(row['inner_gain_pp']))])
            units[name][va] = outer[name]
            actions[name][va] = (s[va] + alpha * outer[name]).argmin(1)
    require(max(scales + temps + optima) < 1e-12, 'temperature, calibration or optimum mismatch')
    for name, action in actions.items():
        np.testing.assert_array_equal(action, [int(r[name+'_action']) for r in rows])
        np.testing.assert_allclose(pp[idx, action], [float(r[name+'_pp']) for r in rows], atol=1e-13, rtol=0)
    for name in KEYS:
        record = reach[name]
        full = (s + units[name]).argmin(1)
        selected = actions[name]
        full_cost = pp[idx, full]
        changed = full != a0
        kept = selected != a0
        require(not np.any(kept & ~changed), 'interior change unreachable at unit strength')
        for field, value in dict(full_step_optimal=(full_cost==0).sum(),
                 full_changes=changed.sum(), reachable_high=(changed & high).sum(), total_high=high.sum(),
                 full_large_harms=((full_cost-baseline)>=1).sum(), retained_high=(kept & high).sum(),
                 retained_changes=kept.sum()).items():
            require(int(record[field]) == value, f'{name}: mismatch in {field}')
        best, individual, count, probes = exhaustive(s, units[name], c, pp)
        pooled = float(baseline.mean() - best[1])
        full_gain = float(baseline.mean() - full_cost.mean())
        retained_gain = float(baseline.mean() - pp[idx, selected].mean())
        require(count == int(changed.sum()) and pooled + 1e-12 >= max(0., full_gain)
                and individual + 1e-12 >= max(pooled, retained_gain), 'invalid bounds')
        # Learned strength varies by fold, so its gain need not be below the shared-alpha oracle.
        error = max(abs(float(record[k]) - value) for k, value in (
                     ('pooled_oracle_gain_pp', pooled), ('oracle_gain_pp', individual),
                     ('full_step_pp', float(full_cost.mean()))))
        require(error < 1e-12, 'hindsight or full strength error')
        diagnostics.append(dict(model=name, hindsight_probes=probes, max_abs_bound_or_full_error=error))
    result = dict(checked_outer_actions=len(rows)*len(actions), inner_searches=len(selections),
                  inner_probes=all_probes, checked_calibrations=len(scales)*len(KEYS),
                  max_abs_temperature_error=float(max(temps)), max_abs_rms_error=float(max(scales)),
                  max_abs_inner_error=float(max(optima)), bounds=diagnostics)
    text = json.dumps(result, indent=2, allow_nan=False)
    (report/'search_check.json').write_text(text+'\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--report', type=Path, default=DEFAULT)
    args = cli.parse_args()
    audit(args.input, args.report)
