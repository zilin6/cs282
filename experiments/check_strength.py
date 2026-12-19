"""Independent exhaustive audit of the B4 decisions, using development data only."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from strength import load_dev, crossfit, ridge_direction

REPORT = Path(__file__).resolve().parents[1] / 'reports' / 'strength'
TERMS = ('A', 'U', 'M', 'F', 'P')


def table(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def exhaustive(s, h, fifo, pp):
    """All line pairs, including intersections above the lower envelope.

    If both endpoints select j, it beats every other line throughout the
    interval by linearity (the smallest-index tie rule also fixes coincident
    lines). Only such contexts can be omitted from the exhaustive sweep.
    """
    a0 = s.argmin(axis=1)
    changed = a0 != (s + h).argmin(axis=1)
    fixed = ~changed
    baseline = pp[np.arange(len(s)), a0]
    fixed_sum = np.array([math.fsum(x[fixed, a0[fixed]]) for x in (fifo, pp)])
    matrix = np.stack([fifo[changed], pp[changed]], axis=2)
    base, delta = s[changed], h[changed]
    points = [np.array([0., 1.])]
    for j in range(1, s.shape[1]):
        diff = delta[:, :j] - delta[:, j, None]
        gap = base[:, j, None] - base[:, :j]
        nonparallel = diff != 0.
        roots = gap[nonparallel] / diff[nonparallel]
        points.append(roots[(roots > 0.) & (roots < 1.)])
    cuts = np.unique(np.concatenate(points))
    probes = np.unique(np.concatenate((cuts, (cuts[:-1] + cuts[1:]) / 2)))
    minimum = np.full(2, np.inf)
    per_best = baseline[changed].copy()
    rows = np.arange(len(base))
    for start in range(0, len(probes), 64):
        t = probes[start:start+64, None, None]
        winners = (base + delta * t).argmin(axis=2)
        values = matrix[rows, winners]
        minimum = np.minimum(minimum, values.sum(axis=1).min(axis=0))
        per_best = np.minimum(per_best, values[:, :, 1].min(axis=0))
    best = (minimum + fixed_sum) / len(s)
    opt_individual = math.fsum(baseline[changed] - per_best) / len(s)
    return best, opt_individual, int(changed.sum()), len(probes)


def run(path, report):
    data = load_dev(path)
    s, c, pp = [data[k] for k in ('risk', 'c', 'pp')]
    rows = table(report / 'oof.csv')
    for field in ('trace_id', 'source', 'ratio', 'fold'):
        np.testing.assert_array_equal(data[field].astype(str), [r[field] for r in rows])
    params = table(report / 'selection.csv')
    selected = {(int(r['fold']), r['model']): r for r in params}
    if len(params) != 25 or len(selected) != 25:
        raise ValueError('Expected five models in each fold')
    outer_actions = np.full((len(s), len(TERMS)), -1, dtype=int)
    directions = np.empty_like(s)
    checks, gaps = [], []
    for k, tr, va, inner, outer in crossfit(data, ridge_direction):
        directions[va] = outer
        minimum, _, reachable, probes = exhaustive(s[tr], inner, c[tr], pp[tr])
        idx = np.flatnonzero(tr)
        detail = dict(fold=k, changed_endpoints=reachable, all_pair_probes=probes)
        for j, model in enumerate(TERMS):
            row = selected[k, model]
            if int(row['inner_reachable']) != reachable:
                raise ValueError('Inner reachable count mismatch')
            alpha = float(row['alpha'])
            if not 0 <= alpha <= 1:
                raise ValueError('Invalid strength')
            action = (s[tr] + inner * alpha).argmin(axis=1)
            empirical = [math.fsum(cost[idx, action]) / len(idx) for cost in (c, pp)]
            np.testing.assert_allclose(empirical, [float(row['inner_fifo']), float(row['inner_pp'])],
                                       atol=1e-13, rtol=0)
            if model in ('F', 'P'):
                column = int(model == 'P')
                gap = abs(float(empirical[column] - minimum[column]))
                gaps.append(gap)
                detail[model + '_abs_optimality_gap'] = gap
            outer_actions[va, j] = (s[va] + outer * alpha).argmin(axis=1)
        checks.append(detail)
    for j, model in enumerate(TERMS):
        np.testing.assert_array_equal(outer_actions[:, j], [int(r[model+'_action']) for r in rows])
        np.testing.assert_allclose(pp[np.arange(len(s)), outer_actions[:, j]],
                                   [float(r[model+'_pp']) for r in rows], atol=1e-13, rtol=0)
    previous = json.loads((report / 'hindsight.json').read_text())
    minimum, individual, reachable, probes = exhaustive(s, directions, c, pp)
    baseline = math.fsum(pp[np.arange(len(s)), s.argmin(axis=1)]) / len(s)
    pooled = baseline - minimum[1]
    winner = (s + directions * float(previous['pooled_alpha'])).argmin(axis=1)
    attained = math.fsum(pp[np.arange(len(s)), winner]) / len(s)
    errors = [abs(baseline - previous['mean_baseline_pp']), abs(pooled - previous['pooled_gain']),
              abs(individual - previous['personalized_gain']), abs(attained - minimum[1])]
    if (max(gaps + errors) > 1e-13 or reachable != previous['reachable']
            or not (individual + 1e-13 >= pooled >= -1e-13)):
        raise ValueError('Search, reachability, or hindsight discrepancy')
    result = dict(inner_folds=checks, max_abs_inner_gap=max(gaps), checked_outer_actions=int(outer_actions.size),
                  hindsight_probes=probes, pooled_gain_pp=float(pooled), personalized_gain_pp=individual,
                  max_abs_hindsight_error=float(max(errors)))
    (report / 'search_check.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--report', type=Path, default=REPORT)
    args = parser.parse_args()
    run(args.input, args.report)
