"""B18. Test a full-cost proposal against a fixed alternative under source deletion."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from capacity import read
from residual_cv import BOOT, ROOT, SEED, check, write
from shrinkage import report_transfer, worker
from strength import evaluate, load_dev

MODELS = 'AVCWFGKR'
PAIRS = 'AV AC AW AF AG AK AR VG WG CK WK VF WF RF RG RK VW CW'.split()
REPORTS = ROOT/'reports'


def decisions(risks, base, full):
    """Risks have axes scene, deleted source, action. Ties stay at the base."""
    check(risks.ndim == 3 and len(base) == len(full) == len(risks), 'incompatible scores')
    check(np.isfinite(risks).all() and risks.shape[1] > 0, 'bad deletion predictions')
    idx = np.arange(len(base))
    margins = risks[idx, :, base]-risks[idx, :, full]
    return np.where((margins > 0).all(1), full, base), margins


def roles(author, base, full):
    return np.select([base == full, base == author, full == author],
                     ['agree', 'only_full', 'only_base'], default='both_different')


def matched(delta, take, keys, count=None):
    """Only disagreement rows. Count has one column per row, one row per resample."""
    weights = np.ones((1, len(keys))) if count is None else np.atleast_2d(count)
    check(weights.shape[1] == len(keys), 'bad resampling counts')
    unique, group = np.unique(keys, return_inverse=True)
    design = np.eye(len(unique))[group]
    size = weights @ design
    adopted = weights @ (design*take[:, None])
    benefit = weights @ (design*delta[:, None])
    rate = np.divide(adopted, size, out=np.zeros_like(size), where=size > 0)
    return (weights @ (take*delta) - (rate*benefit).sum(1)), rate[:, group]


def compare(src, ratio, role, use, gain):
    """Re-estimate matched adoption rates inside each paired bootstrap draw."""
    mask = role != 'agree'
    ids = np.flatnonzero(mask)
    ds, take = gain[ids], use[ids].astype(float)
    names = sorted(set(src))
    keys = (src[ids], np.array(['|'.join(r) for r in zip(src[ids], ratio[ids], role[ids])]))
    rng = np.random.default_rng(SEED)
    n = len(src)//2
    boot = np.empty((BOOT, 2))
    for j in range(0, BOOT, 128):
        k = min(BOOT-j, 128)
        draws = rng.integers(0, n, size=(k, n))
        count = np.bincount((draws + n*np.arange(k)[:, None]).ravel(), minlength=k*n)
        multiplicities = count.reshape(k, n)[:, ids//2]
        for m, labels in enumerate(keys):
            boot[j:j+k, m] = matched(ds, take, labels, multiplicities)[0]/len(src)
    for m, labels in enumerate(keys):
        total, probs = matched(ds, take, labels)
        p = probs[0]
        selection = np.zeros(len(src))
        selection[ids] = (take-p)*ds
        mixed = (p > 0) & (p < 1)
        np.testing.assert_allclose(selection.sum(), total[0], atol=1e-12)
        lo, hi = np.quantile(boot[:, m], [.025, .975])
        yield dict(strata=('source', 'detail')[m], discord=len(ids), adopted=int(take.sum()),
                   mixed_groups=len(set(labels[mixed])), mixed_rows=mixed.sum(),
                   actual_gain=(take@ds)/len(src), random_gain=(p@ds)/len(src),
                   selection_gain=selection.mean(),
                   source_equal_selection=np.mean([selection[src == g].mean() for g in names]),
                   lo=lo, hi=hi)


def reference(data, report, models):
    ref = read(REPORTS/report/'oof.csv')
    for name in ('trace_id', 'ratio', 'source'):
        np.testing.assert_array_equal(data[name], [r[name] for r in ref])
    return {m: np.array([int(r[m+'_action']) for r in ref]) for m in models}


def run(path, mat, out, jobs):
    data = load_dev(path)
    check(not out.exists() or not any(out.iterdir()), 'use an empty directory')
    src, s = data['source'], data['risk']
    names = sorted(set(src))
    check(len(names) == 10, 'wrong cohort')
    acts = reference(data, 'matrix_control/source', 'AVCW')
    acts.update(reference(data, 'robust_mix', 'R'))
    np.testing.assert_array_equal(s.argmin(1), acts['A'])
    # Shared fits exclude both the evaluation source and the deleted training source.
    spec = [(path, mat, omit) for omit in combinations(names, 2)]
    risk = np.full((len(s), 9, s.shape[1]), np.nan)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for omit, pred, _ in pool.map(worker, spec):
            for g, other in (omit, omit[::-1]):
                slot = [a for a in names if a != g].index(other)
                mask = src == g
                risk[mask, slot, :] = s[mask]+pred[g][:, 1]
    acts['F'] = np.where(acts['V'] == acts['W'], acts['V'], acts['A'])
    pairs, controls, decomposition = [], [], []
    for base, gate in ('VG', 'CK'):
        start, w = acts[base], acts['W']
        acts[gate], margins = decisions(risk, start, w)
        role = roles(acts['A'], start, w)
        change = acts[gate] != start
        for i in np.flatnonzero(w != start):
            pairs.append(dict(trace_id=data['trace_id'][i], ratio=data['ratio'][i], source=src[i],
                              base=base, role=role[i], adopt=int(change[i]),
                              **{f'margin_{j}': x for j, x in enumerate(margins[i])}))
        # Only scoring and controls below this line receive held-out costs.
        ids = np.arange(len(s))
        gain = data['pp'][ids, start]-data['pp'][ids, w]
        controls += [dict(base=base, **r) for r in compare(src, data['ratio'], role, change, gain)]
        for scope in ['all', *names]:
            mask = np.ones(len(src), bool) if scope == 'all' else src == scope
            for part in ['discord', 'only_full', 'only_base', 'both_different']:
                keep = mask & ((role != 'agree') if part == 'discord' else (role == part))
                v = gain[keep]
                yes = change[keep]
                decomposition.append(dict(scope=scope, base=base, role=part, total=mask.sum(),
                        discord=keep.sum(), adopted=yes.sum(), wins=(v > 0).sum(), losses=(v < 0).sum(),
                        adopted_wins=(v[yes] > 0).sum(), adopted_losses=(v[yes] < 0).sum(),
                        all_gain=v.sum()/mask.sum(), accepted=v[yes].sum()/mask.sum(),
                        rejected=v[~yes].sum()/mask.sum(), hindsight=np.maximum(0, v).sum()/mask.sum(),
                        severe_if_all=(v <= -1).sum(), severe_adopted=(v[yes] <= -1).sum()))
    actions = np.column_stack([acts[m] for m in MODELS])
    out.mkdir(parents=True, exist_ok=True)
    write(out/'pairs.csv', pairs)
    write(out/'matched.csv', controls)
    write(out/'decomposition.csv', decomposition)
    write(out/'transfer.csv', report_transfer(data, actions, PAIRS, MODELS))
    evaluate(out, data, MODELS, PAIRS, actions)
    for name in ('summary.csv', 'contrasts.csv'):
        write(out/name, [r for r in read(out/name) if not r['scope'].startswith('fold_')])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--matrix', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--jobs', type=int, default=16)
    args = cli.parse_args()
    run(args.input, args.matrix, args.out, args.jobs)
