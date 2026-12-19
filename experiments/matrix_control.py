"""B12. Is the new correction useful given only labels and the original matrix?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import numpy as np

from capacity import read
from direction import softmin, temperature, transform
from local_ridge import calibrate, solve
from residual_cv import ROOT, center, check, interval, write
from strength import evaluate, load_dev

MODELS = 'AMDUVCW'
PAIRS = 'AV MV VW VC CW MU MD DU DC UW AM AD AU AC AW'.split()


def matrix(path):
    manifest = (ROOT/'references/model.sha256').read_text().splitlines()
    expected, = [line.split()[0] for line in manifest if line.endswith('cost_matrix.npy')]
    check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, 'wrong author matrix')
    mat = np.load(path, allow_pickle=False)
    check(mat.shape == (18, 18) and np.isfinite(mat).all(), 'bad matrix')
    return mat


def correct(z, other, s, t, held, q, tau, method):
    """S and T refer to training rows. The held-out side has only risks and features."""
    w, _, details = solve(z, t-s, q, method)
    coef, rms = calibrate(z, w, tau)
    return (held + other@coef).argmin(1), dict(**details, raw_rms=rms)


def class_only(z, other, s, y, held, q, tau, mat):
    # This path receives integer labels, no instance costs or fitted cost means.
    target = mat[:, y].T
    return [correct(z, other, s, target, held, q, tau, m) for m in 'UW']


def fit(job):
    path, author_path, field, held_group = job
    data, mat = load_dev(path), matrix(author_path)
    va = data[field] == held_group
    tr = ~va
    check(tr.any() and va.any() and (va[::2] == va[1::2]).all(), 'bad split')
    z, v = transform(data['x'][tr], data['x'][va])
    s, held, c = data['risk'][tr], data['risk'][va], data['c'][tr]
    tau = temperature(s)
    q = softmin(s, tau)
    y = c.argmin(1)
    predictions = dict(zip('MV', class_only(z, v, s, y, held, q, tau, mat)))
    # Check the orientation against the earlier development residuals.
    np.testing.assert_allclose(center(c-mat[:, y].T), data['d'][tr], rtol=0., atol=1e-12)
    count = np.eye(c.shape[1])[y]
    mean = (count.T@c/np.maximum(1., count.sum(0))[:, None])[y]
    for names, t in [('DC', mean), ('UW', c)]:
        for name, method in zip(names, 'UW'):
            predictions[name] = correct(z, v, s, t, held, q, tau, method)
    acts = np.column_stack([held.argmin(1)] + [predictions[m][0] for m in MODELS[1:]])
    notes = [dict(held=held_group, train_n=tr.sum(), held_n=va.sum(), tau=tau,
                  model=m, **predictions[m][1]) for m in MODELS[1:]]
    return field, va, acts, notes


def previous(field, data, a):
    for m in 'AUCW':
        if field == 'source':
            ref = 'source_transfer'
        else:
            ref = 'local_ridge/unit' if m == 'U' else 'ridge_supervision'
        rows = read(ROOT/'reports'/ref/'oof.csv')
        for key in ('trace_id', 'fold', 'source', 'ratio'):
            np.testing.assert_array_equal(data[key].astype(str), [r[key] for r in rows])
        np.testing.assert_array_equal(a[:, MODELS.index(m)], [int(r[m+'_action']) for r in rows])


def effects(data, actions):
    loss = dict(zip(MODELS, np.take_along_axis(data['pp'], actions, axis=1).T))
    src = data['source'][::2]
    rows = []
    delta = {a+b: loss[a]-loss[b] for a, b in PAIRS}
    delta['interaction'] = delta['VW']-delta['MU']
    values = np.column_stack(list(delta.values())).reshape(-1, 2, len(delta)).mean(1)
    bounds = interval(values)
    for i, key in enumerate(delta):
        v = values[:, i]
        means = np.array([v[src == group].mean() for group in sorted(set(src))])
        rows.append(dict(contrast=key, gain_pp=v.mean(), lo=bounds[0, i], hi=bounds[1, i],
                         source_equal_pp=means.mean(), without_tencent_cbs_pp=v[src != 'Tencent CBS'].mean()))
    return rows


def run(path, mat, out, jobs):
    check(not out.exists() or not any(out.iterdir()), 'use empty output directory')
    data = load_dev(path)
    matrix(mat)
    spec = [(path, mat, field, group) for field in ('fold', 'source')
            for group in sorted(set(data[field]))]
    check(len(spec) == 15, 'unexpected partition')
    acts = {k: np.full((len(data['fold']), len(MODELS)), -1, dtype=int) for k in ('fold', 'source')}
    notes = {k: [] for k in acts}
    with ProcessPoolExecutor(max_workers=min(jobs, len(spec))) as pool:
        for field, va, predictions, logs in pool.map(fit, spec):
            check((acts[field][va] == -1).all(), 'duplicate prediction')
            acts[field][va] = predictions
            notes[field].extend(logs)
    for field, chosen in acts.items():
        check((chosen >= 0).all(), 'incomplete predictions')
        previous(field, data, chosen)
        folder = out if field == 'fold' else out/'source'
        folder.mkdir(parents=True, exist_ok=True)
        print(field)
        evaluate(folder, data, MODELS, PAIRS, chosen)
        if field == 'source':
            for name in ('summary.csv', 'contrasts.csv'):
                write(folder/name, [r for r in read(folder/name) if not r['scope'].startswith('fold_')])
        write(folder/'fits.csv', notes[field])
        report = effects(data, chosen)
        write(folder/'effects.csv', report)
        print('interaction', report[-1]['gain_pp'], report[-1]['lo'], report[-1]['hi'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--matrix', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--jobs', type=int, default=15)
    args = cli.parse_args()
    run(args.input, args.matrix, args.out, args.jobs)
