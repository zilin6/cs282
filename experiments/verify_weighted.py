"""Recompute B9–B13 public point estimates and cross-check frozen decisions.

Standard library only. Aggregates cannot recover unreported labels, refit models,
or reproduce confidence intervals computed from unpublished error vectors.
"""
from collections import Counter, defaultdict
from itertools import product
import math

from verify_decisions import ROOT, read, require, same, verify


FOLDS = '12345'
B9 = ROOT/'local_ridge'
B10 = ROOT/'ridge_supervision'
B11 = ROOT/'source_transfer'


def indexed(path, fields, keys):
    rows = read(path)
    result = {tuple(r[k] for k in fields.split()): r for r in rows}
    require(len(result) == len(rows) and result.keys() == set(keys),
            f'missing, extra or duplicated records in {path.name}')
    return result


def ledger(folder, models, pairs, reference, known):
    """Check overall statistics and consistency of costs across all public runs."""
    verify(folder, models, pairs, reference)
    rows = read(folder/'oof.csv')
    for costs, row in zip(known, rows):
        for m in models:
            a, y = row[m+'_action'], row[m+'_pp']
            same(costs.setdefault(a, y), y)
    return rows


def anchor(rows, ref, keys):
    for i, (row, old) in enumerate(zip(rows, ref)):
        for k in keys:
            require(row[k+'_action'] == old[k+'_action'], f'{k} changed at row {i}')
            same(row[k+'_pp'], old[k+'_pp'])


def path_check(baseline, points):
    # For affine risks, each action wins on at most one interval of step sizes.
    seen = set()
    previous = None
    last_step = None
    for step, action in sorted([(0., baseline), *points]):
        if action != previous:
            require(step != last_step and action not in seen, 'inconsistent affine step decisions')
            seen.add(action)
        previous, last_step = action, step


def errors(reference):
    combinations = list(product(('shared', 'raw'), ('centered', 'closest_two', 'local')))
    rows = indexed(B9/'errors.csv', 'setting metric model',
                   [(*k, m) for k in combinations for m in 'AUEW'])
    gaps = indexed(B9/'error_differences.csv', 'setting metric', combinations)
    for key in combinations:
        mse = {m: float(rows[(*key, m)]['mse']) for m in 'AUEW'}
        require(mse['A'] > 0 and min(mse.values()) >= 0, 'invalid squared error')
        same(mse['A'], rows['shared', key[1], 'A']['mse'])
        for m in mse:
            same(rows[(*key, m)]['reduction_vs_A'], 1-mse[m]/mse['A'])
        same(gaps[key]['U_minus_W'], mse['U']-mse['W'])
        require(float(gaps[key]['lo']) <= float(gaps[key]['hi']), 'reversed error interval')
    ranks = indexed(B9/'rank.csv', 'group', [('all',), ('baseline_ge_1',), ('baseline_lt_1',)])
    base = [float(r['A_pp']) for r in reference]
    for (key,), r in ranks.items():
        ys = [y for y in base if key == 'all' or (y >= 1) == (key == 'baseline_ge_1')]
        same(r['n'], len(ys))
        same(r['rank1'], ys.count(0.))
        same(sum(int(r[k]) for k in ('rank1', 'rank2', 'rank3plus')), len(ys))
        require(0 <= float(r['median_optimal_mass']) <= 1, 'invalid mass')
    for k in ('rank1', 'rank2', 'rank3plus'):
        same(ranks['all',][k], int(ranks['baseline_ge_1',][k])+int(ranks['baseline_lt_1',][k]))


def ridge(reference, known):
    pairs = 'UW UE EW AU AE AW'
    shared = ledger(B9, 'AUEW', pairs, reference, known)
    unit = ledger(B9/'unit', 'AUEW', pairs, reference, known)
    own = ledger(B9/'individual', 'AQFGUEW', pairs+' QG QU GW FG FW AQ AF AG', reference, known)
    anchor(own, reference, 'QF')
    selection = indexed(B9/'selection.csv', 'fold model', product(FOLDS, [*'QFGUEW', 'shared']))
    solver = indexed(B9/'solver.csv', 'outer omitted model',
                     [(i, j, m) for i in FOLDS for j in '0'+FOLDS if i != j for m in 'UEW'])
    for (i, j, m), row in solver.items():
        require(0 <= float(row['kkt']) < 1e-10 and float(row['penalty']) > 0, 'bad solver report')
        same(row['tau'], solver[i, j, 'W']['tau'])
        if m == 'E':
            same(row['penalty'], solver[i, j, 'W']['penalty'])
        if j == '0':
            same(row['penalty'], selection[i, m]['lambda_outer'])
    for old in read(ROOT/'direction/selection.csv'):
        i, m = old['fold'], old['model']
        if m in 'QF':
            new = selection[i, m]
            same(old['alpha'], new['alpha'])
            same(old['inner_gain_pp'], new['inner_gain_pp'])
            same(old['inner_points'], new['candidates'])
            same(old['outer_train_tau'], solver[i, '0', 'W']['tau'])
    alpha = {k: float(r['alpha']) for k, r in selection.items()}
    require(all(0 <= a <= 1 for a in alpha.values()), 'bad step size')
    for a, b, c in zip(shared, unit, own):
        f = a['fold']
        for m in 'UEW':
            col = m+'_action'
            path_check(a['A_action'], [(alpha[f, 'shared'], a[col]), (1., b[col]), (alpha[f, m], c[col])])
    errors(reference)
    print('B9 verified B5 anchors, step paths, rank totals and error arithmetic')
    return shared, unit, own, alpha, solver


def supervision(reference, known, b9):
    shared, unit, own, alpha, solver = b9
    pairs = 'CW BW CB ZC ZW AZ AC AB AW'
    full, scaled, step = [ledger(B10/sub, 'AZCBW', pairs, reference, known)
                          for sub in ('', 'shared', 'step')]
    anchor(full, unit, 'W')
    anchor(scaled, shared, 'W')
    for a, b, g, prev in zip(full, scaled, step, own):
        f = a['fold']
        for m in 'ZCBW':
            path_check(a['A_action'], [(alpha[f, 'shared'], b[m+'_action']), (1., a[m+'_action'])])
        # B9 G has its own step size. B10 W in the step folder uses the same
        # direction at unit strength, so these two actions need not coincide.
        path_check(a['A_action'], [(alpha[f, 'G'], prev['G_action']), (1., g['W_action'])])
    fits = indexed(B10/'fits.csv', 'fold model method', product(FOLDS, 'ZCBW', ('ridge', 'step')))
    for (f, m, kind), fit in fits.items():
        ref = solver[f, '0', 'W']
        same(fit['tau'], ref['tau'])
        if kind == 'ridge':
            same(fit['penalty'], ref['penalty'])
            require(0 <= float(fit['kkt']) < 1e-10, 'bad supervision fit')
            if m == 'W':
                same(fit['raw_rms'], ref['raw_rms'])
    print('B10 verified W anchors, step paths and fit summaries')


def transfer(reference, known):
    models = 'AUCBW'
    pairs = 'AW UW CW BW CB AC AB AU'
    rows = ledger(B11, models, pairs, reference, known)
    sizes = Counter(r['source'] for r in rows)
    largest = 'Tencent CBS'
    require(len(sizes) == 10 and sizes[largest] == 2*2696, 'wrong source cohort')
    training = indexed(B11/'training.csv', 'held_source model', product(sizes, models[1:]))
    for (src, model), r in training.items():
        require(r['layer'] == 'correction_only', 'wrong transfer scope')
        same(r['alpha'], 1)
        same(r['train_sources'], len(sizes)-1)
        for side, n in [('held', sizes[src]), ('train', len(rows)-sizes[src])]:
            same(r[side+'_contexts'], n)
            same(r[side+'_traces'], n//2)
        same(r['tau'], training[src, 'W']['tau'])
        if model != 'U':
            same(r['penalty'], training[src, 'W']['penalty'])
        require(0 <= float(r['kkt']) < 1e-10, 'bad transfer fit')
    scopes = ['all', 'ratio_0.001', 'ratio_0.1'] + ['source_'+src for src in sizes]
    summary = indexed(B11/'summary.csv', 'scope model', product(scopes, models))
    contrasts = indexed(B11/'contrasts.csv', 'scope first second',
                        [(s, a, b) for s in scopes for a, b in pairs.split()])
    for (scope, m), r in summary.items():
        n = sizes[scope[7:]] if scope.startswith('source_') else len(rows)
        same(r['traces'], n//2)
        same(r['contexts'], n//2 if scope.startswith('ratio_') else n)
    table = indexed(B11/'transfer.csv', 'first second', map(tuple, pairs.split()))
    for (a, b), row in table.items():
        values = defaultdict(list)
        for left, right in zip(rows[::2], rows[1::2]):
            values[left['source']].append(sum(float(r[a+'_pp'])-float(r[b+'_pp']) for r in (left, right))/2)
        means = {s: math.fsum(v)/len(v) for s, v in values.items()}
        for src, mean in means.items():
            at = 'source_'+src
            same(contrasts[at, a, b]['gain_pp'], mean)
            same(float(summary[at, a]['mean_pp'])-float(summary[at, b]['mean_pp']), mean)
        same(row['trace_weighted_pp'], math.fsum(map(math.fsum, values.values()))/(len(rows)//2))
        same(row['source_equal_pp'], math.fsum(means.values())/len(means))
        other = [v for s, vs in values.items() if s != largest for v in vs]
        same(row['without_tencent_cbs_pp'], math.fsum(other)/len(other))
        same(row['better_sources'], sum(x > 1e-12 for x in means.values()))
        same(row['tied_sources'], sum(abs(x) <= 1e-12 for x in means.values()))
        same(row['worse_sources'], sum(x < -1e-12 for x in means.values()))
    print('B11 verified training counts, source means, equal weighting and Tencent CBS exclusion')


def controlled_runs(reference, known):
    for mode in ('', 'source'):
        models, pairs = 'AMDUVCW', 'AV MV VW VC CW MU MD DU DC UW AM AD AU AC AW'
        folder = ROOT/'matrix_control'/mode
        rows = ledger(folder, models, pairs, reference, known)
        if mode:
            anchor(rows, read(B11/'oof.csv'), 'UCW')
        else:
            anchor(rows, read(B10/'oof.csv'), 'CW')
            anchor(rows, read(B9/'unit/oof.csv'), 'U')
        verify_effects(folder, rows, pairs, True)
        local = ROOT/'locality'/mode
        names, links = 'ARKVEPW', 'KV RK RV PW EP EW AV AW VW'
        compared = ledger(local, names, links, reference, known)
        anchor(compared, rows, 'VW')
        if not mode:
            anchor(compared, read(B9/'unit/oof.csv'), 'E')
        verify_effects(local, compared, links, False)
        groups = Counter(r['source' if mode else 'fold'] for r in rows)
        for root, methods in [(folder, models[1:]), (local, names[1:])]:
            log = indexed(root/'fits.csv', 'held model', product(groups, methods))
            for (group, m), r in log.items():
                same(r['held_n'], groups[group])
                same(r['train_n'], len(rows) - groups[group])
                same(r['tau'], log[group, 'W']['tau'])
                require(0 <= float(r['kkt']) < 1e-10, 'invalid residual')
                if root == local:
                    same(r['penalty'], log[group, 'W']['penalty'])
                    require(float(r['trace_error']) < 1e-10 and float(r['sum_error']) < 1e-8,
                            'invalid matched total or trace')
    print('B12/B13 decision anchors, fit counts and source-weighted effects verified')


def verify_effects(folder, rows, pairs, interaction):
    names = pairs.split() + (['interaction'] if interaction else [])
    table = indexed(folder/'effects.csv', 'contrast', [(name,) for name in names])
    for name in names:
        r = table[name,]
        values = defaultdict(list)
        for item in rows:
            def gain(key):
                return float(item[key[0]+'_pp'])-float(item[key[1]+'_pp'])
            d = gain('VW')-gain('MU') if name == 'interaction' else gain(name)
            values[item['source']].append(d)
        same(r['gain_pp'], math.fsum(map(math.fsum, values.values()))/len(rows))
        same(r['source_equal_pp'], math.fsum(math.fsum(v)/len(v) for v in values.values())/len(values))
        other = [x for s, vs in values.items() if s != 'Tencent CBS' for x in vs]
        same(r['without_tencent_cbs_pp'], math.fsum(other)/len(other))
        require(float(r['lo']) <= float(r['hi']), 'invalid interval')


def main():
    reference = read(ROOT/'direction/oof.csv')
    require(len(reference) == 6570 and len({r['trace_id'] for r in reference}) == 3285,
            'invalid reference set')
    for a, b in zip(reference[::2], reference[1::2]):
        require(all(a[k] == b[k] for k in ('trace_id', 'source', 'fold')) and
                (a['ratio'], b['ratio']) == ('0.001', '0.1'), 'unpaired trace')
    known = [{r[m+'_action']: r[m+'_pp'] for m in 'AQFPK'} for r in reference]
    b9 = ridge(reference, known)
    supervision(reference, known, b9)
    transfer(reference, known)
    controlled_runs(reference, known)


if __name__ == '__main__':
    main()
