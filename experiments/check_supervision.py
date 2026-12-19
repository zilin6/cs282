"""Independent 2x2 supervision audit. Requires only the frozen development input."""
import argparse
import json
from pathlib import Path

import numpy as np
from check_strength import exhaustive, table
from strength import load_dev

DEFAULT = Path(__file__).resolve().parents[1] / 'reports' / 'supervision'
PAIRS = ('CF', 'KP')
NAMES = 'ACFKP'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reconstruct(data, train, held):
    require(not np.any(train & held), 'fold overlap')
    x, risk, c, pp = (data[k][train] for k in ('x', 'risk', 'c', 'pp'))
    n, actions = c.shape
    y = np.argmin(c, axis=1)
    np.testing.assert_array_equal(y, pp.argmin(1))
    mu, sd = x.mean(0), x.std(0)
    values = (np.concatenate((x, data['x'][held])) - mu) / np.where(sd < 1e-12, 1., sd)
    radii = np.sqrt(np.maximum(x.shape[1], np.einsum('ij,ij->i', values, values)))
    z = values / radii[:, None]
    z -= z[:n].mean(axis=0)
    gap = np.diff(np.partition(risk, 1, axis=1)[:, :2], axis=1).ravel()
    tau = np.median(gap[gap > 0])
    logits = -risk / tau
    q = np.exp(logits - np.logaddexp.reduce(logits, axis=1)[:, None])
    jac = q[:, :, None] * (np.eye(actions)[None, :, :] - q[:, None, :])

    def gradient(loss):
        score = np.einsum('nij,nj->ni', jac, loss)
        return (z[:n].T @ score) / (n * tau)

    steps, angles = {}, {}
    for pair, cost in zip(PAIRS, (c, pp)):
        class_avg = np.empty_like(cost)
        for cls in np.unique(y):
            class_avg[y == cls] = cost[y == cls].mean(axis=0)
        compressed, full = gradient(class_avg), gradient(cost)
        np.testing.assert_allclose(gradient(cost - class_avg), full-compressed, atol=1e-12, rtol=1e-11)
        for key, matrix in zip(pair, (compressed, full)):
            rms = np.linalg.norm(z[:n] @ matrix) / np.sqrt(n)
            coef = matrix * (tau / rms) if rms else np.zeros_like(matrix)
            np.testing.assert_allclose(np.linalg.norm(z[:n] @ coef)/np.sqrt(n), tau, atol=1e-13, rtol=0)
            steps[key] = z[n:] @ coef
        cos = np.sum((full / np.linalg.norm(full)) * (compressed / np.linalg.norm(compressed)))
        delta = np.linalg.norm(full - compressed) / np.linalg.norm(full)
        angles[pair] = (cos, delta)
    return steps, angles


def check_ledger(data, acts, folder, metrics):
    rows = table(folder / 'oof.csv')
    for key in ('trace_id', 'fold', 'ratio', 'source'):
        np.testing.assert_array_equal(data[key].astype(str), [row[key] for row in rows])
    idx = np.arange(len(rows))
    costs = {}
    for key in NAMES:
        np.testing.assert_array_equal(acts[key], [int(r[key+'_action']) for r in rows])
        costs[key] = data['pp'][idx, acts[key]]
        np.testing.assert_allclose(costs[key], [float(r[key+'_pp']) for r in rows], atol=1e-12, rtol=0)
    gains = [(costs[left]-costs[right]).reshape(-1, 2).mean(1) for left, right in PAIRS]
    delta = gains[0]-gains[1]
    rng = np.random.default_rng(282)
    boot = np.concatenate([rng.choice(delta, (100, len(delta))).mean(1) for _ in range(100)])
    low, high = np.percentile(boot, [2.5, 97.5])
    reference = np.array([gains[0].mean(), gains[1].mean(), delta.mean(), low, high])
    recorded = [float(metrics[k]) for k in ('fifo_gain', 'pp_gain', 'difference', 'lo', 'hi')]
    return float(np.max(abs(reference - recorded)))


def run(path, report):
    data = load_dev(path)
    s, c, pp, fold = (data[k] for k in ('risk', 'c', 'pp', 'fold'))
    selection = {(int(r['fold']), r['pair']): r for r in table(report/'selection.csv')}
    gradients = {(int(r['fold']), r['unit']): r for r in table(report/'gradients.csv')}
    interactions = {r['setting']:r for r in table(report/'interaction.csv')}
    require(len(selection)==len(gradients)==10 and len(interactions)==2, 'unexpected record count')
    plans = {mode:{k:np.full(len(s), -1, dtype=int) for k in NAMES} for mode in ('shared','unit')}
    for acts in plans.values():
        acts['A'] = s.argmin(1)
    errors, probes = [], 0
    cosine_error, delta_error = [], []
    for i in range(1,6):
        train, held = fold != i, fold == i
        require(train.sum()==5256 and held.sum()==1314, 'wrong fold size')
        inner = {key:np.full_like(s, np.nan) for key in NAMES[1:]}
        for j in range(1,6):
            if j == i:
                continue
            tr, va = train & (fold != j), fold == j
            require(tr.sum()==3942 and not np.any(held & (tr | va)), 'inner fold overlap')
            predictions, _ = reconstruct(data, tr, va)
            for key, value in predictions.items():
                inner[key][va] = value
        outer, angles = reconstruct(data, train, held)
        for pair, unit in zip(PAIRS, ('FIFO','pp')):
            row = gradients[i, unit]
            cos, delta = angles[pair]
            cosine_error.append(abs(cos - float(row['cosine'])))
            delta_error.append(abs(delta - float(row['relative_delta'])))
            row = selection[i,pair]
            alpha = float(row['alpha'])
            require(0 <= alpha <= 1, 'invalid strength')
            # Interleave rather than stack directions, giving the two models equal weight.
            h = np.stack([inner[key][train] for key in pair], axis=1).reshape(-1,18)
            require(np.isfinite(h).all(), 'incomplete inner predictions')
            v, costs, loss = (np.repeat(x[train],2,axis=0) for x in (s,c,pp))
            optimum, _, _, count = exhaustive(v,h,costs,loss)
            probes += count
            orig = loss[np.arange(len(v)), v.argmin(1)].mean()
            actual = loss[np.arange(len(v)), (v+alpha*h).argmin(1)].mean()
            errors.extend([abs(actual-optimum[1]), abs(orig-optimum[1]-float(row['mean_inner_gain']))])
            for key in pair:
                plans['shared'][key][held] = (s[held] + alpha*outer[key]).argmin(1)
                plans['unit'][key][held] = (s[held] + outer[key]).argmin(1)
    interaction_errors = [check_ledger(data, plans[mode], report/subdir, interactions[mode])
                          for mode, subdir in [('shared','.'), ('unit','unit')]]
    require(max(errors+cosine_error+delta_error+interaction_errors) < 1e-12, 'inconsistent supervision estimates')
    result = dict(actions_checked_per_setting=len(s)*len(NAMES), settings=['shared','unit'],
                  checked_shared_steps=len(selection), inner_probes=probes,
                  max_abs_inner_error=float(max(errors)), checked_gradient_pairs=len(gradients),
                  max_abs_cosine_error=float(max(cosine_error)),
                  max_abs_relative_delta_error=float(max(delta_error)),
                  max_abs_interaction_or_interval_error=max(interaction_errors))
    text = json.dumps(result, indent=2, allow_nan=False)
    (report/'search_check.json').write_text(text+'\n', encoding='utf-8')
    print(text)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--report', type=Path, default=DEFAULT)
    args=cli.parse_args()
    run(args.input, args.report)
