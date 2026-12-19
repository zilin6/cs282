"""B20. Preserve the author matrix column and add only within-block cost deviations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from alignment import blocked, DRAWS
from capacity import read
from check_matrix_control import solve_many
from direction import softmin, temperature, transform
from matrix_control import matrix
from residual_cv import ROOT, SEED, check, interval, write
from strength import load_dev

MODELS = ('A', 'V', 'B', 'W', 'X', 'D', 'E', 'F', 'Q001', 'Q200')
PAIRS = ('AV', 'AB', 'AW', 'AX', 'VX', 'BW', 'WX', 'VB', 'VF', 'DE', 'EF', 'VD', 'AF', 'FX')
REPORTS = ROOT/'reports'


def targets(c, v, b, donor):
    """Assemble V,B,W,X and the same permutations as B19. Fold-local input only."""
    shifted = v+(c-b)
    permuted = c.reshape(-1, 2, c.shape[1])[donor].reshape(len(donor), *c.shape)
    return np.concatenate([np.stack([v, b, c, shifted], axis=2), permuted.transpose(1, 2, 0)], axis=2)


def worker(job):
    path, mat, field, held = job
    data = load_dev(path)
    va = data[field] == held
    tr = ~va
    check(tr.any() and va.any() and np.array_equal(va[::2], va[1::2]), 'unpaired traces')
    c, s = data['c'][tr], data['risk'][tr]
    keys = np.random.default_rng(SEED).random((DRAWS, len(va)//2))
    b, donors, _ = blocked(c, data['source'][tr], keys[:, tr[::2]])
    v = matrix(mat)[:, c.argmin(1)].T
    z, other = transform(data['x'][tr], data['x'][va])
    tau = temperature(s)
    q = softmin(s, tau)
    rhs = targets(c, v, b, donors)
    rhs -= s[:, :, None]
    coef, rms, kkt = solve_many(z, q, rhs, local=True)
    del rhs
    cv, cb, cw, cx = np.moveaxis(coef[:, :, :4], 2, 0)
    identity = float(np.abs((cx-cv)-(cw-cb)).max())
    check(identity < 1e-11, 'nonlinear raw fit')
    # By the same affine identity, Q = V + P - B before any RMS adjustment.
    qcoef = coef[:, :, 4:]+(cv-cb)[:, :, None]
    fitted = z @ qcoef.reshape(len(cv), -1)
    qrms = np.sqrt((fitted.reshape(*s.shape, DRAWS)**2).sum(axis=(0, 1))/len(s))
    del fitted
    check(np.min(rms) > 0 and np.min(qrms) > 0, 'zero correction')
    fixed = np.concatenate((coef[:, :, :4]*(tau/rms[:4]), coef[:, :, 1:4]*(tau/rms[0])), axis=2)
    original = data['risk'][va]

    def choose(weights):
        h = (other@weights.reshape(len(cv), -1)).reshape(*original.shape, -1)
        return (original[:, :, None]+h).argmin(1).astype(np.int8)

    random = choose(qcoef*(tau/qrms))
    shuffled = choose(coef[:, :, 4:]*(tau/rms[4:]))
    actions = np.column_stack((original.argmin(1), choose(fixed), random[:, [0, -1]])).astype(np.int8)
    log = dict(split=field, held=held, train_traces=tr.sum()//2, evaluated=va.sum()//2,
               max_kkt=kkt, identity_error=identity, negative_rows=((v+(c-b)) < 0).any(1).sum(),
               label_changes=((v+(c-b)).argmin(1) != c.argmin(1)).sum(),
               tau=tau, **{'rms_'+m: r for m, r in zip('VBWX', rms[:4])})
    return field, va, actions, random, shuffled, log


def effects(source, loss, actions):
    primary = {key: loss[key[0]]-loss[key[1]] for key in PAIRS}
    primary.update(interaction=primary['VX']-primary['BW'], common_interaction=primary['VF']-primary['DE'],
                   QX=loss['Q']-loss['X'], PW=loss['P']-loss['W'])
    primary['permutation_interaction'] = primary['QX']-primary['PW']
    primary['calibration_difference'] = primary['VX']-primary['VF']
    a = np.column_stack(list(primary.values()))
    lo, hi = interval(a.reshape(-1, 2, len(primary)).mean(1))
    groups = sorted(set(source))
    rows = []
    for g in ['all', *groups]:
        mask = source == g if g != 'all' else np.ones(len(source), bool)
        for j, (key, values) in enumerate(primary.items()):
            y = values[mask]
            concrete = key in PAIRS
            different = (actions[key[0]][mask] != actions[key[1]][mask]) if concrete else None
            rows.append(dict(scope=g, contrast=key, traces=len(y)//2,
                             gain_pp=y.mean(), source_equal=np.mean([values[source == s].mean()
                             for s in groups]) if g == 'all' else '',
                             lo=lo[j] if g == 'all' else '', hi=hi[j] if g == 'all' else '',
                             changed=different.sum() if concrete else '',
                             wins=(y > 0).sum() if concrete else '', losses=(y < 0).sum() if concrete else '',
                             severe=(y <= -1).sum() if concrete else ''))
    return rows


def summarize(out, data, field, chosen, random, shuffled):
    src, pp = data['source'], data['pp']
    check(min(chosen.min(), random.min(), shuffled.min()) >= 0, 'incomplete prediction')
    out.mkdir(parents=True)
    idx = np.arange(len(src))
    action = dict(zip(MODELS, chosen.T))
    loss = {m: pp[idx, a] for m, a in action.items()}
    folder = 'matrix_control'+('/source' if field == 'source' else '')
    rows = read(REPORTS/folder/'oof.csv')
    for m in 'AVW':
        np.testing.assert_array_equal(action[m], [int(r[m+'_action']) for r in rows])
    for k in ('source', 'trace_id', 'ratio'):
        np.testing.assert_array_equal(data[k], [r[k] for r in rows])
    old = read(REPORTS/'alignment/audit.csv')
    np.testing.assert_array_equal(action['B'], [int(r['action']) for r in old
                                               if r['split'] == field and r['model'] == 'B'])
    p, q = [np.take_along_axis(pp, a, axis=1) for a in (shuffled, random)]
    loss.update(P=p.mean(1), Q=q.mean(1))
    groups = sorted(set(src))
    old_draws = read(REPORTS/'alignment'/(field+'_draws.csv'))[2:]
    np.testing.assert_allclose(p.mean(0), [float(r['mean_pp']) for r in old_draws], rtol=0, atol=1e-13)
    qx = q-loss['X'][:, None]
    pw = p-loss['W'][:, None]
    samples = [dict(draw=j+1, QX=qx[:, j].mean(), PW=pw[:, j].mean(),
                    interaction=(qx[:, j]-pw[:, j]).mean(),
                    QX_source=np.mean([qx[src == g, j].mean() for g in groups]))
               for j in range(DRAWS)]
    records = []
    for i in idx:
        info = {k: data[k][i] for k in ('trace_id', 'source', 'fold', 'ratio')}
        for m in MODELS:
            info[m+'_action'], info[m+'_pp'] = action[m][i], loss[m][i]
        info.update(P_pp=loss['P'][i], Q_pp=loss['Q'][i])
        records.append(info)
    summary = [dict(model=m, mean_pp=value.mean(),
                    source_pp=np.mean([value[src == g].mean() for g in groups]),
                    severe_vs_A=((value-loss['A']) >= 1).sum() if m in MODELS else '',
                    changed_vs_A=(action[m] != action['A']).sum() if m in MODELS else '')
               for m, value in loss.items()]
    mc = []
    for key in ('QX', 'PW', 'interaction', 'QX_source'):
        d = np.array([r[key] for r in samples])
        mc.append(dict(contrast=key, mean=d.mean(), mc_se=d.std(ddof=1)/np.sqrt(len(d)),
                       positive=(d > 0).sum(), repetitions=len(d)))
    write(out/'oof.csv', records)
    write(out/'summary.csv', summary)
    write(out/'draws.csv', samples)
    write(out/'mc.csv', mc)
    write(out/'effects.csv', effects(src, loss, action))


def run(path, mat, out, jobs):
    data = load_dev(path)
    check(not out.exists() or not any(out.iterdir()), 'use fresh directory')
    spec = [(path, mat, f, g) for f in ('source', 'fold') for g in sorted(set(data[f]))]
    check(len(spec) == 15, 'invalid cohort')
    storage = {f: [np.full((len(data['source']), k), -1, dtype=np.int8)
                   for k in (len(MODELS), DRAWS, DRAWS)] for f in ('source', 'fold')}
    logs = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for field, mask, a, random, shuffled, log in pool.map(worker, spec):
            check((storage[field][0][mask] == -1).all(), 'overlapping holdouts')
            for dest, values in zip(storage[field], (a, random, shuffled)):
                dest[mask] = values
            logs.append(log)
    for field in storage:
        summarize(out/field, data, field, *storage[field])
    write(out/'fits.csv', logs)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--matrix', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--jobs', type=int, default=15)
    args = cli.parse_args()
    run(args.input, args.matrix, args.out, args.jobs)
