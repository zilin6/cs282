"""Check B21 public decisions, paired effects, draw summaries and fit diagnostics.

The diagnostic ranges do not reproduce the constrained training targets.
Only the first and last N draws have public scene-level actions.
"""
import math
from collections import defaultdict
from statistics import mean, stdev

from verify_alignment import ROOT, check, index, read, same

BASE = ROOT / 'recenter'
OUT = ROOT / 'projection'
MODELS = (*'AVWXJZ', 'N001', 'N200')
PAIRS = 'XZ VZ XJ JZ WZ AZ AV AX AW AJ'.split()


def fit_bounds(key, record, rows, old, coverage):
    n = int(record['train_rows'])
    check(n == 6570-rows == 2*int(old['train_traces']), key)
    check(0 < int(record['cells']) == int(coverage['cells']) <= n//2, key)
    check(0 <= int(record['violations']) == int(old['label_changes']) <= n, key)
    check(int(record['projected_violations']) == 0 and
          0 <= int(record['new_ties']) <= int(record['projected_ties']) <= n, key)
    check(0 <= float(record['max_mean_error']) < 1e-12 and
          0 <= float(record['max_clip_mean_error']) < math.inf and
          0 <= float(record['max_kkt']) < 1e-10 and
          0 <= float(record['retained_energy']) <= 1+1e-12, key)


def verify(split, fits, old_fits, coverage, costs):
    folder = OUT / split
    keys = ('trace_id', 'ratio')
    prev = index(read(BASE/split/'oof.csv'), *keys)
    out = index(read(folder/'oof.csv'), *keys)
    check(len(out) == 6570 and out.keys() == prev.keys(), 'B20 coverage')
    traces = {t for t, _ in out}
    check(len(traces) == 3285 and all((t, r) in out for t in traces for r in ('0.001','0.1')),
          'trace pairing')
    source, held = defaultdict(list), defaultdict(list)
    loss = {m: {} for m in (*MODELS, 'N', 'Q')}
    for k, r in out.items():
        p = prev[k]
        check(all(r[f] == p[f] for f in ('source', 'fold')), k)
        source[r['source']].append(k)
        held[r[split]].append(k)
        for m in (*'AVBWXDEF', 'Q001', 'Q200'):
            a, v = int(p[m+'_action']), float(p[m+'_pp'])
            same(v, costs.setdefault((k, a), v), (k, m))
        for m in MODELS:
            a, v = int(r[m+'_action']), float(r[m+'_pp'])
            check(0 <= a < 18 and 0 <= v <= 100, (k, m))
            same(v, costs.setdefault((k, a), v), (k, a))
            if m in ('A','V','W','X'):
                check(a == int(p[m+'_action']), (k, m))
            loss[m][k] = v
        loss['N'][k], loss['Q'][k] = float(r['N_pp']), float(p['Q_pp'])
        remaining = 200*loss['N'][k]-loss['N001'][k]-loss['N200'][k]
        check(-1e-10 <= remaining <= 19800+1e-10, (k, 'N'))
    check(len(source) == 10 and len(held) == (10 if split == 'source' else 5), split)
    for h, rows in held.items():
        key = (split, h)
        fit_bounds(key, fits.pop(key), len(rows), old_fits[key], coverage[key])

    def means(rows):
        return {m: math.fsum(y[k] for k in rows)/len(rows) for m, y in loss.items()}

    def changed(x, y, rows):
        return sum(out[k][x+'_action'] != out[k][y+'_action'] for k in rows)

    pooled = means(out)
    by_source = {s: means(rows) for s, rows in source.items()}
    equal = {m: mean(v[m] for v in by_source.values()) for m in loss}
    summary = index(read(folder/'summary.csv'), 'model')
    for m in 'AVWXJZN':
        r = summary.pop((m,))
        same(r['mean_pp'], pooled[m], m)
        same(r['source_pp'], equal[m], m)
        if m != 'N':
            check(int(r['changed_vs_A']) == changed('A', m, out) and
                  int(r['severe_vs_A']) == sum(loss[m][k]-loss['A'][k] >= 1 for k in out), m)
    check(not summary, 'extra model')

    def effects(y):
        d = {a+b: y[a]-y[b] for a, b in (*PAIRS, 'NZ', 'QX')}
        d['interaction'] = d['NZ']-d['QX']
        return d

    reported = index(read(folder/'effects.csv'), 'scope', 'contrast')
    weighted = effects(equal)
    for scope, rows in [('all', out), *source.items()]:
        for name, value in effects(pooled if scope == 'all' else by_source[scope]).items():
            row = reported.pop((scope, name))
            check(int(row['traces'])*2 == len(rows), scope)
            same(row['gain_pp'], value, (scope, name))
            if scope == 'all':
                same(row['source_equal'], weighted[name], name)
            if name in PAIRS:
                x, y = name
                diff = [loss[x][k]-loss[y][k] for k in rows]
                counts = (changed(x, y, rows), sum(t > 0 for t in diff),
                          sum(t < 0 for t in diff), sum(t <= -1 for t in diff))
                check(tuple(int(row[f]) for f in ('changes','wins','losses','severe')) == counts,
                      (scope, name))
    check(not reported, 'extra effects')

    draws = index(read(folder/'draws.csv'), 'draw')
    prior = index(read(BASE/split/'draws.csv'), 'draw')
    check(len(draws) == len(prior) == 200, 'draw count')
    for j in range(1, 201):
        r = draws[str(j),]
        same(r['QX'], float(prior[str(j),]['QX']), j)
        same(r['interaction'], float(r['NZ'])-float(r['QX']), j)
        if j in (1, 200):
            m = f'N{j:03}'
            same(r['NZ'], pooled[m]-pooled['Z'], m)
            same(r['NZ_source'], equal[m]-equal['Z'], m)
    mc = index(read(folder/'mc.csv'), 'contrast')
    d = effects(pooled)
    for name in ('NZ', 'QX', 'interaction', 'NZ_source'):
        values = [float(r[name]) for r in draws.values()]
        target = weighted['NZ'] if name == 'NZ_source' else d[name]
        same(mean(values), target, name)
        row = mc.pop((name,))
        same(row['mean'], mean(values), name)
        same(row['mc_se'], stdev(values)/math.sqrt(len(values)), name)
        check(int(row['positive']) == sum(t > 0 for t in values)
              and int(row['repetitions']) == len(values), name)
    check(not mc, 'extra MC rows')
    print(split, 'verified 6570 contexts, 143 effects, 200 draws, 4 MC summaries',
          *(f'{name} {d[name]:+.9f}' for name in ('XZ','VZ','NZ','interaction')))


if __name__ == '__main__':
    fits = index(read(OUT/'fits.csv'), 'split', 'held')
    old = index(read(BASE/'fits.csv'), 'split', 'held')
    coverage = index(read('coverage.csv'), 'split', 'held')
    costs = {}
    for split in ('source', 'fold'):
        verify(split, fits, old, coverage, costs)
    check(not fits, 'extra fit records')
