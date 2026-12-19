"""Verify B16's source-deletion experiment from the sparse public ledger.

Checks logged exclusions and selection arithmetic, not private data access or
the inner optimization itself. F retains B15's beta only for decomposition.
"""
from collections import defaultdict
from itertools import combinations, permutations, product
import math

from verify_decisions import ROOT, read, require, same
from verify_shrinkage import check_path, indexed


HERE = ROOT/'source_stability'
BASE = ROOT/'shrinkage'
MODELS = 'AVWHTDF'
PAIRS = 'VT DT AT AV AD AW AH VH WH HT WT VF FT'.split()
CBS = 'Tencent CBS'


def cohort():
    rows = read(BASE/'oof.csv')
    require(len(rows) == 6570 and len({r['trace_id'] for r in rows}) == 3285,
            'unexpected B15 cohort')
    reference, known = {}, defaultdict(dict)
    groups = defaultdict(list)
    for a, b in zip(rows[::2], rows[1::2]):
        require(all(a[k] == b[k] for k in ('trace_id', 'source', 'fold')) and
                (a['ratio'], b['ratio']) == ('0.001', '0.1'), 'unpaired reference')
        for r in (a, b):
            key = r['trace_id'], r['ratio']
            require(key not in reference, 'repeated context')
            reference[key] = r
            groups[r['source']].append(key)
            for m in 'AVWHTD':
                action, loss = int(r[m+'_action']), float(r[m+'_pp'])
                same(known[key].setdefault(action, loss), loss)
    require(len(groups) == 10 and len(groups[CBS]) == 5392, 'wrong sources')
    return groups, reference, known


def selections(groups):
    sources = sorted(groups)
    counts = {s: len(groups[s])//2 for s in sources}
    omitted = [g for k in (2, 3) for g in combinations(sources, k)]
    logs = indexed(HERE/'fits.csv', 'omitted model',
                   [('|'.join(g), m) for g in omitted for m in 'VW'])
    old_fits = {(r['omit_1'], r['omit_2'], r['model']): r for r in read(BASE/'fits.csv')}
    for exc in omitted:
        tag = '|'.join(exc)
        retained = set(sources).difference(exc)
        for model in 'VW':
            r = logs[tag, model]
            same(r['train_traces'], sum(counts[s] for s in retained))
            same(r['train_sources'], len(retained))
            require(0 <= float(r['kkt']) < 1e-10 and float(r['raw_rms']) > 0, 'invalid fit')
            for k in ('penalty', 'tau'):
                same(r[k], logs[tag, 'V'][k])
            if len(exc) == 2:
                old = old_fits[(*exc, model)]
                for k in ('penalty', 'tau', 'raw_rms', 'train_traces', 'train_sources'):
                    same(r[k], old[k])
    selected = indexed(HERE/'selection.csv', 'held_source removed', permutations(sources, 2))
    prior = indexed(BASE/'selection.csv', 'held_source', [(s,) for s in sources])
    result = {}
    for (held, removed), r in selected.items():
        train = set(sources)-{held, removed}
        require(len(train) == 8, 'wrong source count')
        same(r['slot'], sorted(set(sources)-{held}).index(removed))
        n = sum(counts[s] for s in train)
        same(r['train_traces'], n)
        # Each inner fit leaves out the two outer exclusions and its validation
        # source. Each of the eight retained sources supplies validation rows once.
        for val in train:
            tag = '|'.join(sorted([held, removed, val]))
            same(logs[tag, 'V']['train_traces'], n-counts[val])
            same(logs[tag, 'V']['train_sources'], 7)
        other = selected[removed, held]
        for k in ('train_traces', 'candidates', 'beta_T', 'beta_D',
                  'inner_V_pp', 'inner_W_pp', 'inner_H_pp', 'inner_T_pp', 'inner_D_pp'):
            same(r[k], other[k])
        beta = dict(V=0., W=1., H=.5, T=float(r['beta_T']), D=float(r['beta_D']))
        cost = {m: float(r['inner_'+m+'_pp']) for m in beta}
        require(all(0 <= v <= 100 for v in cost.values()), 'invalid inner costs')
        require(int(r['candidates']) >= 2 and 0 <= beta['T'] <= 1, 'invalid continuous selection')
        require(beta['D'] == float(cost['W'] < cost['V']-1e-14), 'invalid endpoint selection')
        same(cost['D'], cost['W'] if beta['D'] else cost['V'])
        require(cost['T'] <= min(cost.values())+1e-12, 'T worse than known candidate')
        for m, k in combinations(beta, 2):
            if beta[m] == beta[k]:
                same(cost[m], cost[k])
        # F never enters the two training selection checks above.
        beta['F'] = float(r['beta_F'])
        same(beta['F'], prior[held,]['beta_T'])
        require('inner_F_pp' not in r, 'unexpected diagnostic in selection objectives')
        result[held, removed] = beta
    return result


def deletion_gains(groups, reference, known, beta):
    sparse = {}
    for r in read(HERE/'changes.csv'):
        group = r['source'], r['removed']
        key = r['trace_id'], r['ratio']
        require(group in beta and key in reference and reference[key]['source'] == group[0],
                'unrecognized sparse key')
        require((group, key) not in sparse, 'repeated sparse row')
        require(r['A_action'] == reference[key]['A_action'], 'A changed')
        require(any(r[m+'_action'] != r['A_action'] for m in MODELS), 'redundant sparse row')
        for m in MODELS:
            action, loss = int(r[m+'_action']), float(r[m+'_pp'])
            require(0 <= action < 18 and 0 <= loss <= 100, 'invalid action or cost')
            same(known[key].setdefault(action, loss), loss)
        check_path(r, beta[group])
        sparse[group, key] = r
    records = indexed(HERE/'by_deletion.csv', 'source removed', beta)
    gains = {}
    for pair, r in records.items():
        keys = groups[pair[0]]
        same(r['traces'], len(keys)//2)
        # Missing cases use A for every policy, contributing zero to all gains
        # and counts. Keep the *full* denominator for each deletion.
        listed = [sparse[pair, key] for key in keys if (pair, key) in sparse]
        g = {}
        for p in PAIRS:
            a, b = p
            g[p] = math.fsum(float(v[a+'_pp'])-float(v[b+'_pp']) for v in listed)/len(keys)
            same(r[p], g[p])
        same(r['T_large_harm'], sum(float(v['A_pp'])-float(v['T_pp']) <= -1 for v in listed))
        for m in 'VD':
            same(r[m+'T_changes'], sum(v[m+'_action'] != v['T_action'] for v in listed))
        same(g['VF']+g['FT'], g['VT'])
        gains[pair] = g
    print('B16 sparse ledger:', len(sparse), 'changed rows out of', 9*len(reference), 'contexts')
    return gains


def aggregates(groups, reference, gains):
    ranges = indexed(HERE/'ranges.csv', 'source contrast', product(groups, PAIRS))
    averages = {}
    for (s, p), r in ranges.items():
        values = [g[p] for (held, omit), g in gains.items() if held == s]
        require(len(values) == 9, 'incomplete source sweep')
        averages[s, p] = math.fsum(values)/9
        same(r['minimum'], min(values))
        same(r['maximum'], max(values))
        same(r['mean'], averages[s, p])
        same(r['better'], sum(v > 1e-12 for v in values))
        same(r['tied'], sum(abs(v) <= 1e-12 for v in values))
        same(r['worse'], sum(v < -1e-12 for v in values))
    scopes = {'all': sorted(groups), 'other_589': sorted(set(groups)-{CBS}),
              **{'source_'+s: [s] for s in groups}}
    summary = indexed(HERE/'summary.csv', 'scope contrast', product(scopes, PAIRS))
    split = indexed(HERE/'decomposition.csv', 'scope', [(scope,) for scope in scopes])
    for scope, members in scopes.items():
        n = sum(len(groups[s]) for s in members)
        means = {}
        for p in PAIRS:
            r = summary[scope, p]
            means[p] = math.fsum(averages[s, p]*len(groups[s]) for s in members)/n
            same(r['gain_pp'], means[p])
            same(r['traces'], n//2)
            if scope == 'all':
                same(r['source_equal_pp'], math.fsum(averages[s, p] for s in members)/len(members))
            else:
                require(not r['source_equal_pp'], 'unexpected source mean')
            if n > 2:
                require(float(r['lo']) <= float(r['hi']), 'reversed interval')
            else:
                require(not r['lo'] and not r['hi'], 'interval reported for one trace')
        old = math.fsum(float(reference[k]['V_pp'])-float(reference[k]['T_pp'])
                        for s in members for k in groups[s])/n
        diag = split[scope,]
        same(diag['old_VT'], old)
        same(diag['new_VF'], means['VF'])
        same(diag['new_VT'], means['VT'])
        same(diag['refit_effect'], means['VF']-old)
        same(diag['retune_effect'], means['FT'])
        same(old+float(diag['refit_effect'])+float(diag['retune_effect']), means['VT'])


def main():
    groups, reference, known = cohort()
    beta = selections(groups)
    gains = deletion_gains(groups, reference, known, beta)
    aggregates(groups, reference, gains)
    print('B16 verified 90 deletions, 165 training sets, 130 ranges, 156 means and 12 decompositions')


if __name__ == '__main__':
    main()
