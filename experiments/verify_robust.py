"""Audit B17 decisions, inner choices and aggregate gains from public records.

Uses only the standard library. The published curves support checking maximizers,
not rebuilding unavailable inner predictions or refitting the models.
"""
from bisect import bisect_left
from collections import defaultdict
from itertools import product
import math

from verify_decisions import ROOT, read, require, same, verify
from verify_shrinkage import check_path, indexed

FOLDER = ROOT/'robust_mix'
B15 = ROOT/'shrinkage'
MODELS = 'AVWHTSRP'
PAIRS = 'AR TR SR HR RP AP AV AW AH AT AS TS'
KEYS = ('trace_gain', 'source_gain', 'worst')


def mean(values):
    return math.fsum(values)/len(values)


def curve_selection(data, selection):
    """Check all candidate endpoints and interval midpoints in tie-break order."""
    rows = sorted(data, key=lambda r: int(r['order']))
    n = len(rows)
    require(n >= 3 and n % 2 == 1 and int(selection['candidates']) == n, 'bad candidate count')
    half = n//2
    beta = [float(r['beta']) for r in rows]
    cuts = beta[:1]+beta[half+1:]
    require(cuts[0] == 0 and cuts[-1] == 1 and all(a < b for a, b in zip(cuts, cuts[1:])),
            'not a [0, 1] partition')
    for i, (a, b) in enumerate(zip(cuts, cuts[1:]), 1):
        same(beta[i], a+(b-a)/2)
    for i, r in enumerate(rows):
        require(int(r['order']) == i, 'candidate order mismatch')
        gt, gs, worst = (float(r[k]) for k in KEYS)
        require(-100 <= gt <= 100 and -100 <= gs <= 100, 'bad gain')
        same(worst, min(gt, gs))
    coefficients = dict(V=0., W=1., H=.5)
    for m, objective in zip('TSR', KEYS):
        high = max(float(r[objective]) for r in rows)
        chosen = next(r for r in rows if float(r[objective]) >= high-1e-14)
        coefficients[m] = float(chosen['beta'])
        require(float(selection['beta_'+m]) == coefficients[m], 'wrong maximizing beta '+m)
        for k in KEYS:
            same(selection[m+'_'+k], chosen[k])
    require(int(selection['fallback']) == int(float(selection['R_worst']) <= 0), 'bad fallback flag')
    h = bisect_left(cuts, .5)
    return coefficients, (rows[0], rows[-1], rows[half+h if cuts[h] == .5 else h])


def selections(groups):
    keys = [(s,) for s in groups]
    chosen = indexed(FOLDER/'selection.csv', 'held_source', keys)
    old = indexed(B15/'selection.csv', 'held_source', keys)
    curves = defaultdict(list)
    for row in read(FOLDER/'curves.csv'):
        curves[row['held_source']].append(row)
    require(curves.keys() == groups.keys(), 'source mismatch')
    count = 0
    for src, group in groups.items():
        sel, ref = chosen[src,], old[src,]
        coef, fixed = curve_selection(curves[src], sel)
        same(ref['beta_T'], coef['T'])
        same(ref['candidates'], sel['candidates'])
        base = mean([float(r['A_pp']) for s in groups if s != src for r in groups[s]])
        for m, point in zip('VWH', fixed):
            same(base-float(ref['inner_'+m+'_pp']), point['trace_gain'])
        same(base-float(ref['inner_T_pp']), sel['T_trace_gain'])
        rule = 'A' if int(sel['fallback']) else 'R'
        count += int(rule == 'A')
        for r in group:
            check_path(r, coef)
            require(r['P_action'] == r[rule+'_action'], 'fallback decision mismatch')
            same(r['P_pp'], r[rule+'_pp'])
    print('Checked', sum(map(len, curves.values())), 'candidates, T/S/R choices and', count, 'fallback sources')


def check_stats(r, n, nc):
    same(r['contexts'], n)
    same(r['traces'], n//nc)


def summaries(rows, groups):
    scopes = {'all': rows, **{'source_'+s: v for s, v in groups.items()},
              'ratio_0.001': rows[::2], 'ratio_0.1': rows[1::2]}
    stats = indexed(FOLDER/'summary.csv', 'scope model', product(scopes, MODELS))
    contrasts = indexed(FOLDER/'contrasts.csv', 'scope first second',
                        [(s, a, b) for s in scopes for a, b in PAIRS.split()])
    for scope, subset in scopes.items():
        n, nc = len(subset), 1 if scope.startswith('ratio_') else 2
        costs = {m: [float(r[m+'_pp']) for r in subset] for m in MODELS}
        for m, y in costs.items():
            r = stats[scope, m]
            check_stats(r, n, nc)
            same(r['mean_pp'], mean(y))
            same(r['optimal'], y.count(0.))
            same(r['at_least_1pp'], sum(v >= 1 for v in y))
            same(r['worst_pp'], max(y))
        for a, b in PAIRS.split():
            r = contrasts[scope, a, b]
            check_stats(r, n, nc)
            d = [x-y for x, y in zip(costs[a], costs[b])]
            v = d if nc == 1 else [(x+y)/2 for x, y in zip(d[::2], d[1::2])]
            changed = [row[a+'_action'] != row[b+'_action'] for row in subset]
            same(r['gain_pp'], mean(v))
            same(r['wins'], sum(x > 1e-12 for x in v))
            same(r['ties'], sum(abs(x) <= 1e-12 for x in v))
            same(r['losses'], sum(x < -1e-12 for x in v))
            same(r['changes'], sum(changed))
            same(r['beneficial'], sum(x > 0 for x in d))
            same(r['harmful'], sum(x < 0 for x in d))
            same(r['large_harm'], sum(x <= -1 for x in d))
            same(r['saved_pp'], math.fsum(x for x in d if x > 0)/n)
            same(r['lost_pp'], -math.fsum(x for x in d if x < 0)/n)
            same(r['changed_high_cost'], sum(x >= 1 and sw for x, sw in zip(costs[a], changed)))
            if len(v) > 1:
                same(r['loo_min'], (math.fsum(v)-max(v))/(len(v)-1))
                same(r['loo_max'], (math.fsum(v)-min(v))/(len(v)-1))
            else:
                require(r['loo_min'] == r['loo_max'] == '', 'singleton deletion statistic')
            if scope == 'all':
                require(-100 <= float(r['lo']) <= float(r['hi']) <= 100, 'invalid interval')
            else:
                require(r['lo'] == r['hi'] == '', 'unexpected subgroup interval')
    print('Checked', len(stats), 'summaries and', len(contrasts), 'paired contrasts')


def aggregate(table, gains):
    gt = math.fsum(map(math.fsum, gains.values()))/sum(map(len, gains.values()))
    gs = mean([mean(y) for y in gains.values()])
    for key, value in zip(KEYS, (gt, gs, min(gt, gs))):
        same(table[key], value)


def weighting(groups):
    totals = indexed(FOLDER/'weighting.csv', 'model', [(m,) for m in MODELS])
    removed = indexed(FOLDER/'sensitivity.csv', 'model removed', product(MODELS, groups))
    for m in MODELS:
        values = {s: [float(r['A_pp'])-float(r[m+'_pp']) for r in rows] for s, rows in groups.items()}
        row = totals[m,]
        aggregate(row, values)
        same(row['severe'], sum(g <= -1 for obs in values.values() for g in obs))
        same(row['changed'], sum(r['A_action'] != r[m+'_action'] for rows in groups.values() for r in rows))
        for omit in groups:
            aggregate(removed[m, omit], {s: y for s, y in values.items() if s != omit})
    print('Checked trace/source weighting, worst gain and', len(removed), 'evaluation deletions')


def stress(groups):
    """Rebuild the extra-source-deletion experiment from sparse action changes."""
    folder, b16 = FOLDER/'stress', ROOT/'source_stability'
    pairs = [(s, t) for s in sorted(groups) for t in sorted(groups) if t != s]
    selected = indexed(folder/'selection.csv', 'held_source removed', pairs)
    old = indexed(b16/'selection.csv', 'held_source removed', pairs)
    cases = indexed(folder/'by_deletion.csv', 'source removed', pairs)
    previous = indexed(b16/'by_deletion.csv', 'source removed', pairs)
    ranges = indexed(folder/'ranges.csv', 'source contrast', product(groups, PAIRS.split()))
    totals = indexed(folder/'summary.csv', 'contrast', [(p,) for p in PAIRS.split()])
    # A sparse table omits contexts for which all methods choose A. If V=W=A,
    # the entire affine path (including both B16 and B17 mixes) must also choose A.
    def sparse(path):
        records = read(path/'changes.csv')
        result = {(r['source'], r['removed'], r['trace_id'], r['ratio']): r for r in records}
        require(len(records) == len(result), 'duplicate change')
        return result
    changes, anchors = sparse(folder), sparse(b16)
    require(changes.keys() == anchors.keys(), 'stress changes differ from B16')
    known = {(s, r['trace_id'], r['ratio']): {r[m+'_action']: r[m+'_pp'] for m in MODELS}
             for s, group in groups.items() for r in group}
    effects = defaultdict(list)
    harm, count, seen = defaultdict(set), defaultdict(int), 0
    for s, t in pairs:
        r, ref = selected[s, t], old[s, t]
        slot = sorted(set(groups)-{s}).index(t)
        same(r['slot'], slot)
        same(r['train_traces'], (6570-len(groups[s])-len(groups[t]))//2)
        for key in ('slot', 'train_traces', 'candidates', 'beta_T'):
            same(r[key], ref[key])
        for k in r.keys()-{'held_source', 'removed', 'slot'}:
            same(r[k], selected[t, s][k])
        base = mean([float(v['A_pp']) for src, group in groups.items() if src not in (s,t) for v in group])
        same(r['T_trace_gain'], base-float(ref['inner_T_pp']))
        mix = dict(V=0., W=1., H=.5, **{m: float(r['beta_'+m]) for m in 'TSR'})
        for m in 'TSR':
            require(0 <= mix[m] <= 1, 'invalid deletion beta')
            same(r[m+'_worst'], min(float(r[m+'_'+k]) for k in KEYS[:2]))
            for label, obj in zip('TSR', KEYS):
                require(float(r[label+'_'+obj])+1e-14 >= float(r[m+'_'+obj]), 'dominated choice')
                if mix[m] == mix[label]:
                    same(r[m+'_'+obj], r[label+'_'+obj])
        fallback = float(r['R_worst']) <= 0
        same(r['fallback'], int(fallback))
        rule = 'A' if fallback else 'R'
        values = defaultdict(list)
        for orig in groups[s]:
            key = (s, t, orig['trace_id'], orig['ratio'])
            item = changes.get(key)
            if item is None:
                continue  # zero deltas, still counted in every denominator
            seen += 1
            check_path(item, mix)
            require(item['A_action'] == orig['A_action'] and item['P_action'] == item[rule+'_action'],
                    'unexpected baseline or fallback')
            require(any(item[m+'_action'] != orig['A_action'] for m in 'VW'), 'redundant change')
            point = (s, orig['trace_id'], orig['ratio'])
            for m in MODELS:
                act, y = item[m+'_action'], float(item[m+'_pp'])
                require(int(act) in range(18) and 0 <= y <= 100, 'invalid decision')
                same(y, known[point].setdefault(act, y))
                if m in 'AVWHT':
                    require(act == anchors[key][m+'_action'], 'B16 decision mismatch')
                    same(y, anchors[key][m+'_pp'])
            for p in PAIRS.split():
                d = float(item[p[0]+'_pp'])-float(item[p[1]+'_pp'])
                values[p].append(d)
                if d <= -1:
                    harm[p].add(point)
                    count[p] += 1
        same(cases[s,t]['traces'], len(groups[s])//2)
        for p in PAIRS.split():
            g = math.fsum(values[p])/len(groups[s])
            same(g, cases[s,t][p])
            if p in ('AV','AW','AH','AT'):
                same(g, previous[s,t][p])
            effects[s,p].append(g)
    require(seen == len(changes), 'unknown stress rows')
    for p in PAIRS.split():
        row = totals[p,]
        same(row['severe_count'], count[p])
        same(row['severe_contexts'], len(harm[p]))
        require(-100 <= float(row['lo']) <= float(row['hi']) <= 100, 'bad stress interval')
        group_gain = {}
        for s in groups:
            d = effects[s,p]
            group_gain[s] = mean(d)
            r = ranges[s,p]
            same(r['minimum'], min(d))
            same(r['maximum'], max(d))
            same(r['mean'], mean(d))
            same(r['better'], sum(x > 1e-12 for x in d))
            same(r['tied'], sum(abs(x) <= 1e-12 for x in d))
            same(r['worse'], sum(x < -1e-12 for x in d))
        gt = math.fsum(len(groups[s])*x for s, x in group_gain.items())/6570
        gs = mean(list(group_gain.values()))
        for key, value in zip(KEYS, (gt, gs, min(gt, gs))):
            same(row[key], value)
    print('Checked', len(changes), 'stress changes,', len(pairs), 'held/removed pairs,',
          len(ranges), 'ranges and', len(totals), 'weighted stress contrasts')


def main():
    reference = read(B15/'oof.csv')
    verify(FOLDER, MODELS, PAIRS, reference)
    rows = read(FOLDER/'oof.csv')
    require(len({r['trace_id'] for r in rows}) == 3285, 'wrong trace count')
    groups = defaultdict(list)
    for i, (r, old) in enumerate(zip(rows, reference)):
        require(r['ratio'] == ('0.001', '0.1')[i % 2] and
                all(r[k] == rows[i ^ 1][k] for k in ('trace_id', 'fold', 'source')), 'bad pairing')
        for m in 'AVWHT':
            require(r[m+'_action'] == old[m+'_action'], f'B15 mismatch at {i}, {m}')
            same(r[m+'_pp'], old[m+'_pp'])
        groups[r['source']].append(r)
    require(len(groups) == 10, 'source count')
    selections(groups)
    summaries(rows, groups)
    weighting(groups)
    stress(groups)


if __name__ == '__main__':
    main()
