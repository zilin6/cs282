"""B14 independent split reconstruction and dense numerical audit on development data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path

for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[var] = '1'

import numpy as np

from check_matrix_control import MATRIX, ROOT, REPORTS, load_matrix, require, solve_many, table
from strength import load_dev

CBS, TRIALS = 'Tencent CBS', 100


def audit_pool(data, report):
    """Recreate random positions in each eligible index list without calling B14."""
    src, folds = data['source'][::2], data['fold'][::2]
    groups = sorted(set(zip(src, folds)))
    sources = sorted(set(src))
    draws = table(report/'draws.csv')
    records = {(r['source'], int(r['fold']), int(r['repeat'])): r for r in draws}
    covers = table(report/'coverage.csv')
    coverage = {(r['source'], int(r['fold'])): r for r in covers}
    require(len(groups) == len(covers) == len(coverage) == 38, 'missing coverage groups')
    require(len(records) == len(draws) == TRIALS*len(groups), 'missing draws')
    risk = np.partition(data['risk'], 1, axis=1)
    gaps = (risk[:, 1]-risk[:, 0]).reshape(-1, 2)
    jobs, deviations = [], []
    for name, f in groups:
        held = np.where((src == name) & (folds == f))[0]
        target = np.where((src == name) & (folds != f))[0]
        common = np.where((src != name) & (folds != f))[0]
        extra = np.where((src != name) & (folds == f))[0]
        quota = min(len(target), len(extra)) + len(common)
        larger = np.r_[target if name == CBS else extra, common]
        visits = np.zeros(len(src), dtype=int)
        for rep in range(TRIALS):
            ref = records[name, f, rep]
            seed = np.random.SeedSequence([282, sources.index(name), int(f), rep])
            rng = np.random.Generator(np.random.PCG64(seed))
            if name == CBS:
                same = round(quota*len(target)/(len(target)+len(common)))
                a = target[rng.choice(len(target), size=same, replace=False)]
                b = common[rng.choice(len(common), size=quota-same, replace=False)]
            else:
                a, b = common, extra[rng.choice(len(extra), size=len(target), replace=False)]
            selected = np.sort(np.r_[a, b])
            require(len(selected) == quota and np.all(np.diff(selected) > 0), 'wrong sample size')
            require(not np.intersect1d(held, selected).size, 'held-out trace used for training')
            require((folds[selected] != f).all() if name == CBS else (src[selected] != name).all(),
                    'ineligible training trace')
            require(ref['sampled_pool'] == ('M' if name == CBS else 'O'), 'wrong pool')
            require(int(ref['train_traces']) == quota and int(ref['held_traces']) == len(held) and
                    int(ref['same_source']) == (src[selected] == name).sum(), 'wrong counts')
            encoded = np.zeros((len(src)+7)//8, dtype=np.uint8)
            np.bitwise_or.at(encoded, selected//8, (1 << (selected % 8)).astype(np.uint8))
            require(sha256(encoded.tobytes()).hexdigest() == ref['train_mask_sha256'], 'wrong mask')
            visits[selected] += 1
            margin = gaps[selected].ravel()
            tau = np.quantile(margin[margin > 0], .5)
            deviations.append(abs(float(tau)-float(ref['tau'])))
            if rep == 0 or name == CBS:
                jobs.append((selected, held, rep, tau))
        c = coverage[name, f]
        for key, v in [('larger_pool', len(larger)), ('seen', np.count_nonzero(visits)),
                       ('min_uses', visits[larger].min()), ('max_uses', visits[larger].max())]:
            require(int(c[key]) == v, 'incorrect coverage '+key)
    require(max(deviations) < 1e-14, 'incorrect training temperature')
    return jobs, len(draws), len(groups), max(deviations)


def fit(data, matrix, job):
    """One Cholesky factorization, two RHS. The production code uses iterative CG."""
    train, held, rep, tau = job
    tr = (2*train[:, None]+np.arange(2)).ravel()
    va = (2*held[:, None]+np.arange(2)).ravel()
    x, s, c = (data[k][tr] for k in ('x', 'risk', 'c'))
    sd = x.std(0)
    z = (np.vstack([x, data['x'][va]])-x.mean(0))/np.where(sd < 1e-12, 1., sd)
    z /= np.sqrt(np.maximum(x.shape[1], np.einsum('ij,ij->i', z, z)))[:, None]
    z -= z[:len(x)].mean(0)
    q = np.exp((s.min(1, keepdims=True)-s)/tau)
    q /= q.sum(1, keepdims=True)
    rhs = np.stack([matrix[:, c.argmin(1)].T-s, c-s], axis=2)
    w, rms, kkt = solve_many(z[:len(x)], q, rhs, local=True)
    require((rms > 0).all(), 'empty correction')
    adjusted = w*(tau/rms)
    shifts = (z @ adjusted.reshape(len(w), -1)).reshape(len(z), 18, 2)
    calibrated = np.linalg.norm(shifts[:len(x)], axis=(0, 1))/np.sqrt(len(x))
    error = float(np.max(abs(calibrated-tau)))
    require(error < 1e-12, 'incorrect RMS')
    actions = np.argmin(data['risk'][va, :, None]+shifts[len(x):], axis=1)
    return va, rep, actions, kkt, error


def audit_actions(data, report, chosen):
    rows = table(report/'paired.csv')
    require(len(rows) == len(chosen), 'incorrect ledger length')
    for key in ('source', 'trace_id', 'fold', 'ratio'):
        np.testing.assert_array_equal(data[key].astype(str), [r[key] for r in rows])
    cbs = data['source'] == CBS
    require((chosen[:, 0] >= 0).all() and (chosen[cbs] >= 0).all() and
            (chosen[~cbs, 1:] < 0).all(), 'bad audit coverage')
    pp, s = data['pp'], data['risk']
    baseline = pp[np.arange(len(s)), s.argmin(1)]
    for i, row in enumerate(rows):
        require(baseline[i] == float(row['A_pp']), 'baseline loss')
        for j, method in enumerate('VW'):
            obs = np.zeros(18, dtype=int)
            for item in row[method+'_observed'].split('|'):
                a, freq, val = item.split(':')
                a = int(a)
                require(0 <= a < 18 and obs[a] == 0 and int(freq) > 0, 'bad action count')
                require(pp[i, a] == float(val), 'wrong action cost')
                obs[a] = int(freq)
            require(obs.sum() == TRIALS and obs[chosen[i, 0, j]] > 0, 'unreported checked action')
            if cbs[i]:
                np.testing.assert_array_equal(np.bincount(chosen[i, :, j], minlength=18), obs)
    # Public repeat means add a check on the order, which histograms cannot recover.
    repeats = table(report/'repeats.csv')
    gains = baseline[:, None, None]-pp[np.arange(len(s))[:, None, None], chosen.clip(min=0)]
    worst = []
    for r in repeats:
        scope, rep = r['scope'], int(r['repeat'])
        if rep and scope != 'source_'+CBS:
            continue
        if scope.startswith('source_'):
            keep = data['source'] == scope[7:]
        elif scope.startswith('ratio_'):
            keep = data['ratio'] == scope[6:]
        else:
            require(scope in ('all', 'other_589'), 'unknown scope')
            keep = ~cbs if scope == 'other_589' else np.ones(len(s), dtype=bool)
        j = 'VW'.index(r['model'])
        actual = gains[keep, rep, j].mean()
        # In each context one matched arm is resampled and the other is fixed.
        expected = float(r['mixed_matched'])+float(r['out_matched'])
        fixed = [float(row[r['model']+('_out' if cbs[i] else '_mixed')])
                 for i, row in enumerate(rows) if keep[i]]
        worst.append(abs(float(actual)-(expected-np.mean(fixed))))
    require(len(worst) == 226 and max(worst) < 1e-12, 'repeat gain mismatch')
    return float(max(worst)), int(cbs.sum())


def run(path, matrix_path, report, jobs):
    data, matrix = load_dev(path), load_matrix(matrix_path)
    tasks, draws, groups, tau_error = audit_pool(data, report)
    chosen = np.full((len(data['risk']), TRIALS, 2), -1, dtype=np.int8)
    kkt, scale = [], []
    with ThreadPoolExecutor(max_workers=min(16, jobs)) as pool:
        results = [pool.submit(fit, data, matrix, job) for job in tasks]
        for result in results:
            va, rep, actions, error, rms = result.result()
            require((chosen[va, rep] < 0).all(), 'duplicate prediction')
            chosen[va, rep] = actions
            kkt.append(error)
            scale.append(rms)
    gain_error, count = audit_actions(data, report, chosen)
    result = dict(source_fold_blocks=groups, verified_masks=draws, max_abs_tau_error=tau_error,
                  dense_factorizations=len(tasks), checked_endpoint_fits=2*len(tasks),
                  first_repeat_decisions=2*len(chosen), all_repeats_cbs_decisions=2*TRIALS*count,
                  distinct_checked_decisions=int((chosen >= 0).sum()), max_abs_repeat_gain_error=gain_error,
                  max_relative_normal_equation_error=max(kkt), max_abs_rms_error=max(scale))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--matrix', type=Path, default=ROOT/MATRIX)
    cli.add_argument('--report', type=Path, default=REPORTS/'size_shift')
    cli.add_argument('--jobs', type=int, default=12)
    args = cli.parse_args()
    run(args.input, args.matrix, args.report, args.jobs)
