"""B8. Measure within-label variation and compare three levels of supervision."""
import argparse
import csv
from pathlib import Path

import numpy as np

from direction import fit_step
from residual_cv import ROOT, center, check, write
from strength import choose, evaluate, load_dev

PREVIOUS = ROOT / 'reports/supervision'
NAMES = 'ACBFKLP'
PAIRS = 'CB BF CF KL LP KP AB AL'.split()


def read(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def tables(target, group):
    """Build both tables on the fitting set only. Return their fallback masks."""
    y = target.argmin(1)
    k = target.shape[1]
    def mean(keys, fallback):
        vote = np.eye(len(fallback))[keys]
        count = vote.sum(axis=0)
        total = vote.T @ target
        return np.divide(total, count[:, None], out=fallback.copy(),
                         where=count[:, None] > 0), count == 0
    coarse, missing = mean(y, np.tile(target.mean(axis=0), (k, 1)))
    fine, missing_pair = mean(2*y + group, np.repeat(coarse, 2, axis=0))
    return coarse, fine, missing, missing_pair


def labels(train, group, lookup):
    y = train.argmin(1)
    return lookup[0][y], lookup[1][2*y+group], train


def variation(train, group, held, other, lookup):
    """Diagnostic only. No held-out label enters the fitted direction or action."""
    def squared(x):
        return np.square(center(x)).sum()
    coarse, fine, _ = labels(train, group, lookup)
    total, between, within = squared(train-coarse), squared(fine-coarse), squared(train-fine)
    np.testing.assert_allclose(total, between+within, rtol=1e-12, atol=1e-12)
    hc, hf, _ = labels(held, other, lookup)
    y = held.argmin(1)
    return dict(train_class_sse=total, train_between_sse=between, train_cell_sse=within,
                held_class_sse=squared(held-hc), held_cell_sse=squared(held-hf),
                missing_class=lookup[2][y].sum(), missing_cell=lookup[3][2*y+other].sum())


def check_previous(data, acts, ref):
    rows = read(ref/'oof.csv')
    for key in ('trace_id', 'source', 'ratio', 'fold'):
        np.testing.assert_array_equal(data[key].astype(str), [v[key] for v in rows])
    for key in 'ACFKP':
        np.testing.assert_array_equal(acts[:, NAMES.index(key)], [int(v[key+'_action']) for v in rows])


def run(path, out):
    data = load_dev(path)
    x, s, c, pp, fold = (data[k] for k in ('x', 'risk', 'c', 'pp', 'fold'))
    group = (data['ratio'] == '0.1').astype(int)
    check(not out.exists() or not any(out.iterdir()), 'choose an empty output directory')
    np.testing.assert_array_equal(c.argmin(1), pp.argmin(1))
    steps = {(int(r['fold']), r['pair']): float(r['alpha']) for r in read(PREVIOUS/'selection.csv')}
    acts = np.full((len(s), len(NAMES)), -1, dtype=int)
    acts[:, 0] = s.argmin(1)
    unit = acts.copy()
    stats = []
    for i in range(1, 6):
        tr, va = fold != i, fold == i
        check(tr.sum() == 5256 and va.sum() == 1314, 'fold sizes')
        for name, models, costs in [('FIFO', 'CBF', c), ('pp', 'KLP', pp)]:
            target = costs[tr]
            lookup = tables(target, group[tr])
            alpha = steps[i, models[0] + models[-1]]
            for model, t in zip(models, labels(target, group[tr], lookup)):
                # P accepts an arbitrary training loss. No held-out label or ratio is an input.
                h = fit_step('P', x[tr], s[tr], c[tr], t, x[va])
                acts[va, NAMES.index(model)] = choose(s[va], h, alpha)
                unit[va, NAMES.index(model)] = choose(s[va], h, 1.)
            diagnostic = variation(target, group[tr], costs[va], group[va], lookup)
            stats.append(dict(fold=i, unit=name, alpha=alpha, **diagnostic))

    for pred, ref in [(acts, PREVIOUS), (unit, PREVIOUS/'unit')]:
        check((pred >= 0).all(), 'missing action')
        check_previous(data, pred, ref)
    (out/'unit').mkdir(parents=True)
    write(out/'variation.csv', stats)
    for folder, decisions in [(out, acts), (out/'unit', unit)]:
        evaluate(folder, data, NAMES, PAIRS, decisions)
    for name in ('FIFO', 'pp'):
        def total(key):
            return sum(r[key] for r in stats if r['unit'] == name)
        print(name, 'training between fraction', total('train_between_sse')/total('train_class_sse'),
              'held-out reduction', 1-total('held_cell_sse')/total('held_class_sse'),
              'missing classes/cells', total('missing_class'), total('missing_cell'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    run(args.input, args.out)
