"""Recompute B19 public decision losses, effects and simulation summaries.

Audit and frequency tables do not encode the entire draw-by-scene matrix.
This verifies its published margins, not individual fits or bootstrap intervals.
"""
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, quantiles, stdev

ROOT = Path(__file__).resolve().parents[1] / 'reports'
OUT = ROOT / 'alignment'
ANCHORS = ('W', 'B', 'P001', 'P200')
DRAWS = [f'P{i:03}' for i in range(1, 201)]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def same(actual, expected, key):
    check(math.isclose(float(actual), expected, abs_tol=1e-12, rel_tol=1e-11),
          f'{key}: {actual} != {expected}')


def read(name):
    with (OUT / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def index(rows, *fields):
    result = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        check(key not in result, f'duplicate {key}')
        result[key] = row
    return result


def verify(split, audit, coverage, mc, costs):
    base = ROOT / 'matrix_control'
    ref = index(read((base / 'source' if split == 'source' else base) / 'oof.csv'),
                'trace_id', 'ratio')
    traces = {t for t, _ in ref}
    check(len(ref) == 6570 and len(traces) == 3285, 'reference coverage')
    for t in traces:
        x, y = (ref[t, r] for r in ('0.001', '0.1'))
        check((x['source'], x['fold']) == (y['source'], y['fold']), 'trace split')
    sources, held = defaultdict(list), defaultdict(list)
    for k, row in ref.items():
        sources[row['source']].append(k)
        held[row[split]].append(k)
        for m in 'AMDUVCW':
            a, pp = int(row[m+'_action']), float(row[m+'_pp'])
            same(pp, costs.setdefault((k, a), pp), (k, a))
    check(len(sources) == 10 and len(held) == (10 if split == 'source' else 5), split)

    def validate(row):
        k = (row['trace_id'], row['ratio'])
        check(row['split'] == split and row['source'] == ref[k]['source']
              and row['held'] == ref[k][split], f'wrong holdout {k}')
        a, pp = int(row['action']), float(row['pp'])
        check(0 <= a < 18 and 0 <= pp <= 100, f'invalid decision {k}')
        same(pp, costs.setdefault((k, a), pp), (k, a))
        return k, a

    counts = defaultdict(dict)
    for row in read(split+'_frequency.csv'):
        k, a = validate(row)
        n = int(row['count'])
        check(a not in counts[k] and 0 < n <= 200, f'frequency {k}')
        counts[k][a] = n
    losses = {m: {} for m in (*ANCHORS, 'P')}
    changes, severe = Counter(), Counter()
    for k, row in ref.items():
        w = int(row['W_action'])
        freq = counts[k]
        check(sum(freq.values()) == 200, f'missing draws {k}')
        endpoints = Counter()
        for m in ANCHORS:
            obs = audit.pop((split, *k, m))
            _, a = validate(obs)
            if m == 'W':
                check(a == w, f'W differs from B12 {k}')
            if m.startswith('P'):
                endpoints[a] += 1
            losses[m][k] = costs[k, a]
            changes[m] += a != w
            severe[m] += costs[k, a] - costs[k, w] >= 1
        check(all(freq.get(a, 0) >= n for a, n in endpoints.items()), f'draw endpoints {k}')
        losses['P'][k] = math.fsum(n * costs[k, a] for a, n in freq.items()) / 200
        changes['P'] += 200 - freq.get(w, 0)
        severe['P'] += sum(n for a, n in freq.items() if costs[k, a] - costs[k, w] >= 1)

    def average(m, keys):
        return math.fsum(losses[m][k] for k in keys) / len(keys)

    for h, keys in sorted(held.items()):
        r = coverage.pop((split, h))
        train = 3285 - len(keys)//2
        check(int(r['train']) == train and int(r['evaluated'])*2 == len(keys), h)
        check(int(r['expected_moved']) == train - int(r['cells'])
              and int(r['movable']) == train - int(r['fixed_singletons'])
              and 0 <= int(r['min_moved']) <= float(r['mean_moved']) <= int(r['max_moved'])
              <= int(r['movable']), f'permutation coverage {h}')
        if split == 'fold':
            print('fold', h, 'PW BW PB gains',
                  *(f'{average(x, keys)-average(y, keys):+.9f}' for x,y in ('PW','BW','PB')))

    equal = {m: mean(average(m, keys) for keys in sources.values()) for m in losses}
    effects = index((r for r in read(split+'_effects.csv') if r['metric'] == 'pp'),
                    'scope', 'contrast')
    for scope, keys in [('all', ref), *sources.items()]:
        for x, y in ('PW', 'BW', 'PB'):
            r = effects.pop((scope, x+y))
            check(int(r['traces'])*2 == len(keys), f'{scope} coverage')
            left, right = average(x, keys), average(y, keys)
            for f, val in [('left', left), ('right', right), ('gain', left-right)]:
                same(r[f], val, (scope, x+y, f))
            if scope == 'all':
                same(r['source_equal'], equal[x] - equal[y], (split, x+y))
    check(not effects, 'unexpected pp contrasts')

    draws = index(read(split+'_draws.csv'), 'model')
    check(set(draws) == {(m,) for m in ['W', 'B', *DRAWS]}
          and all(r['split'] == split for r in draws.values()), 'draw coverage')
    for m in losses:
        rows = [draws[d,] for d in (DRAWS if m == 'P' else [m])]
        for metric, value in [('mean_pp', average(m, ref)), ('source_pp', equal[m])]:
            same(mean(float(r[metric]) for r in rows), value, (split, m, metric))
        for metric, tally in [('changes_vs_W', changes), ('severe_vs_W', severe)]:
            check(sum(int(r[metric]) for r in rows) == tally[m], (split, m, metric))
    for metric in ('mean_pp', 'source_pp', 'raw', 'scaled'):
        r = mc.pop((split, metric))
        diff = [float(draws[d,][metric]) - float(draws['W',][metric]) for d in DRAWS]
        q = quantiles(diff, n=40, method='inclusive')
        for f, val in dict(repetitions=200, P_minus_W=mean(diff), sd=stdev(diff),
                           mc_se=stdev(diff)/math.sqrt(200), q025=q[0], q975=q[-1],
                           W_lower=sum(x > 0 for x in diff), ties=diff.count(0)).items():
            same(r[f], val, (split, metric, f))
    print(split, 'verified', len(ref), 'contexts,', len(held), 'holdouts, 200 draws, 33 pp effects')


def main():
    audit = index(read('audit.csv'), 'split', 'trace_id', 'ratio', 'model')
    coverage = index(read('coverage.csv'), 'split', 'held')
    mc = index(read('mc.csv'), 'split', 'metric')
    costs = {}
    for split in ('source', 'fold'):
        verify(split, audit, coverage, mc, costs)
    check(not audit and not coverage and not mc, 'extra records')


if __name__ == '__main__':
    main()
