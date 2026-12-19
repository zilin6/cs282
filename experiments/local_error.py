"""B8 post-hoc diagnostic: errors across all actions vs local competition."""
import argparse
from pathlib import Path
import numpy as np
from capacity import tables, labels, read
from direction import softmin, temperature
from residual_cv import center, write, check
from strength import load_dev


def measures(error, risk, tau):
    pair = np.argsort(risk, axis=1, kind='stable')[:, :2]
    pair_error = np.diff(np.take_along_axis(error, pair, axis=1), axis=1)
    q = softmin(risk, tau)
    weighted = q * (error - (q * error).sum(1, keepdims=True))
    # Verify with the explicit Jacobian on every row.
    jac = -q[:, :, None] * q[:, None, :]
    ix = np.arange(q.shape[1])
    jac[:, ix, ix] += q
    np.testing.assert_allclose(weighted, np.einsum('nij,nj->ni', jac, error), atol=1e-12)
    return dict(all_actions=center(error), closest_two=pair_error, softmax=weighted)


def example(group, target):
    y = target.argmin(1)
    main = np.bincount(y).argmax()
    selected = y == main
    small, large = (target[selected & (group == g)] for g in (0, 1))
    return [dict(fold=1, optimal=main, action=j, small_n=len(small), large_n=len(large),
                 small_pp=small[:, j].mean(), large_pp=large[:, j].mean(),
                 pooled_pp=target[selected, j].mean()) for j in range(target.shape[1])]


def run(path, out):
    data = load_dev(path)
    s, fold = data['risk'], data['fold']
    group = (data['ratio'] == '0.1').astype(int)
    reference = {(int(r['fold']), r['unit']): r for r in read(out/'variation.csv')}
    check(not (out/'local.csv').exists(), 'avoid overwriting results')
    details, summary = [], []
    counts = np.bincount(s.argmin(1), minlength=18)
    top = np.argsort(s, axis=1, kind='stable')[:, :2]
    top_counts = np.bincount(top.ravel(), minlength=18)
    for name, target in [('FIFO', data['c']), ('pp', data['pp'])]:
        totals = {}
        by_action = np.zeros((2, 18))
        for i in range(1, 6):
            tr, va = fold != i, fold == i
            t = target[va]
            lookup = tables(target[tr], group[tr])
            a, b, _ = labels(t, group[va], lookup)
            tau = temperature(s[tr])
            left, right = (measures(t - est, s[va], tau) for est in (a, b))
            for metric in left:
                values = np.array([np.square(err[metric]).sum() for err in (left, right)])
                totals[metric] = totals.get(metric, np.zeros(2)) + values
                if metric == 'all_actions':
                    ref = reference[i, name]
                    np.testing.assert_allclose(values, [float(ref[k]) for k in
                        ('held_class_sse', 'held_cell_sse')], rtol=1e-12)
                    by_action += np.stack([np.square(err[metric]).sum(0) for err in (left, right)])
                summary.append(dict(unit=name, scope=f'fold_{i}', metric=metric,
                    class_sse=values[0], cell_sse=values[1], reduction=1-values[1]/values[0]))
        for metric, (x, y) in totals.items():
            summary.append(dict(unit=name, scope='all', metric=metric,
                                class_sse=x, cell_sse=y, reduction=1-y/x))
        np.testing.assert_allclose(by_action.sum(1), totals['all_actions'], rtol=1e-12)
        diff = by_action[0]-by_action[1]
        rank = np.argsort(-diff, kind='stable')
        for j in rank:
            details.append(dict(unit=name, action=j, A_count=counts[j], top_two_count=top_counts[j],
                                class_sse=by_action[0, j], cell_sse=by_action[1, j],
                                decrease=diff[j], share=diff[j]/diff.sum()))
        print(name, 'largest three contributions', rank[:3], diff[rank[:3]].sum()/diff.sum(),
              'baseline choices', counts[rank[:3]].sum(),
              'top-two slots', top_counts[rank[:3]].sum())
    write(out/'local.csv', summary)
    write(out/'actions.csv', details)
    tr = fold != 1
    write(out/'example.csv', example(group[tr], data['pp'][tr]))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    run(args.input, args.out)
