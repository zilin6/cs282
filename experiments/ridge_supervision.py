"""B10. Hold the local loss fixed and vary the training label resolution."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from capacity import labels, read, tables
from direction import softmin, temperature, transform
from local_ridge import calibrate, solve
from residual_cv import ROOT, check, write
from strength import choose, evaluate, load_dev

MODELS = 'AZCBW'
PAIRS = 'CW BW CB ZC ZW AZ AC AB AW'.split()
B9 = ROOT/'reports/local_ridge'


def targets(c, group):
    coarse, fine, _ = labels(c, group, tables(c, group))
    return dict(Z=np.zeros_like(c), C=coarse, B=fine, W=c)


def train(x, s, c, group, other):
    z, v = transform(x, other)
    tau = temperature(s)
    q = softmin(s, tau)
    notes, fitted = [], {}
    for name, t in targets(c, group).items():
        w, grad, info = solve(z, t-s, q, 'W')
        fitted[name] = {}
        for method, coef in [('ridge', w), ('step', grad)]:
            adjusted, rms = calibrate(z, coef, tau)
            fitted[name][method] = v@adjusted
            notes.append(dict(model=name, method=method, raw_rms=rms, tau=tau,
                              penalty=info['penalty'] if method == 'ridge' else '',
                              kkt=info['kkt'] if method == 'ridge' else ''))
    return fitted, notes


def train_fold(job):
    path, i = job
    data = load_dev(path)
    va = data['fold'] == i
    tr = ~va
    check(va.sum() == 1314 and tr.sum() == 5256, 'wrong split')
    x, s, c = (data[k] for k in ('x', 'risk', 'c'))
    group = (data['ratio'][tr] == '0.1').astype(int)
    fitted, notes = train(x[tr], s[tr], c[tr], group, x[va])
    return i, va, fitted, notes


def run(path, out, jobs):
    check(not out.exists() or not any(out.iterdir()), 'use an empty output directory')
    data = load_dev(path)
    s = data['risk']
    settings = {'ridge': ('ridge', None), 'shared': ('ridge', 'shared'), 'step': ('step', None)}
    alphas = {(int(r['fold']), r['model']): float(r['alpha']) for r in read(B9/'selection.csv')}
    actions = {k: np.full((len(s), len(MODELS)), -1, dtype=int) for k in settings}
    notes = []
    for a in actions.values():
        a[:, 0] = s.argmin(1)
    old_g = np.full(len(s), -1, dtype=int)
    with ProcessPoolExecutor(max_workers=min(jobs, 5)) as pool:
        for i, va, fitted, diag in pool.map(train_fold, [(path, j) for j in range(1, 6)]):
            for name, pred in fitted.items():
                for setting, (method, rule) in settings.items():
                    alpha = 1. if rule is None else alphas[i, rule]
                    actions[setting][va, MODELS.index(name)] = choose(s[va], pred[method], alpha)
            old_g[va] = choose(s[va], fitted['W']['step'], alphas[i, 'G'])
            notes.extend(dict(fold=i, **r) for r in diag)
    for folder, a, model in [('unit', actions['ridge'][:, -1], 'W'), ('', actions['shared'][:, -1], 'W'),
                              ('individual', old_g, 'G')]:
        rows = read(B9/folder/'oof.csv')
        for key in ('trace_id', 'fold', 'ratio'):
            np.testing.assert_array_equal(data[key].astype(str), [r[key] for r in rows])
        np.testing.assert_array_equal(a, [int(r[model+'_action']) for r in rows])
    for setting, pred in actions.items():
        check((pred >= 0).all(), 'missing prediction')
        folder = out if setting == 'ridge' else out/setting
        folder.mkdir(parents=True, exist_ok=True)
        print(setting)
        evaluate(folder, data, MODELS, PAIRS, pred)
    write(out/'fits.csv', notes)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--jobs', type=int, default=5)
    args = cli.parse_args()
    run(args.input, args.out, args.jobs)
