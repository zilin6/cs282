"""Reconstruct B20 public contrasts, anchored draws and Monte Carlo summaries.

Per-scene Q losses exist only for the two endpoint draws and the draw mean.
Checking the other Q draws at scene level requires the private training inputs.
"""
import math
from collections import defaultdict
from statistics import mean, stdev

from verify_alignment import ROOT, check, index, read, same

OUT = ROOT / 'recenter'
MODELS = (*'AVBWXDEF', 'Q001', 'Q200')
PAIRS = 'AV AB AW AX VX BW WX VB VF DE EF VD AF FX'.split()


def verify(split, anchors, fits, known):
    folder = OUT / split
    keys = ('trace_id', 'ratio')
    base = ROOT / 'matrix_control'
    ref = index(read((base / 'source' if split == 'source' else base) / 'oof.csv'), *keys)
    out = index(read(folder / 'oof.csv'), *keys)
    check(out.keys() == ref.keys() and len(out) == 6570, 'B12 coverage')
    traces = {t for t, _ in out}
    check(len(traces) == 3285 and all((t, r) in out for t in traces for r in ('0.001', '0.1')),
          'unpaired traces')
    freq = defaultdict(dict)
    for r in read(split+'_frequency.csv'):
        k, a = (r['trace_id'], r['ratio']), int(r['action'])
        check(k in out and a not in freq[k] and r['held'] == out[k][split], 'B19 frequency')
        freq[k][a] = int(r['count'])
        same(r['pp'], known.setdefault((k, a), float(r['pp'])), (k, a))

    sources, held = defaultdict(list), defaultdict(list)
    losses = {m: {} for m in (*MODELS, 'P', 'Q')}
    for k, row in out.items():
        old, b = ref[k], anchors.pop((split, *k))
        check(row['source'] == old['source'] == b['source'] and row['fold'] == old['fold']
              and row[split] == b['held'], f'wrong holdout {k}')
        sources[row['source']].append(k)
        held[row[split]].append(k)
        for m in 'AMDUVCW':
            a = int(old[m+'_action'])
            same(old[m+'_pp'], known.setdefault((k, a), float(old[m+'_pp'])), (k, a))
        for m in MODELS:
            a, y = int(row[m+'_action']), float(row[m+'_pp'])
            check(0 <= a < 18 and 0 <= y <= 100, f'{k} {m}')
            same(y, known.setdefault((k, a), y), (k, m))
            if m in ('A', 'V', 'W'):
                check(a == int(old[m+'_action']), f'B12 {m} mismatch {k}')
            if m == 'B':
                check(a == int(b['action']), f'B19 B mismatch {k}')
                same(y, float(b['pp']), k)
            losses[m][k] = y
        check(sum(freq[k].values()) == 200, f'B19 missing permutations {k}')
        p = math.fsum(n * known[k, a] for a, n in freq[k].items()) / 200
        same(row['P_pp'], p, (k, 'P'))
        losses['P'][k], losses['Q'][k] = p, float(row['Q_pp'])
        check(0 <= losses['Q'][k] <= 100, f'invalid Q loss {k}')
    check(len(sources) == 10 and len(held) == (10 if split == 'source' else 5), split)
    for h, rows in held.items():
        fit = fits.pop((split, h))
        check(len(rows) == 2*int(fit['evaluated']) == 6570-2*int(fit['train_traces'])
              and 0 <= float(fit['identity_error']) < 1e-11, f'{split} fit {h}')

    def average(m, rows):
        return math.fsum(losses[m][k] for k in rows) / len(rows)

    def changed(x, y, rows):
        return sum(out[k][x+'_action'] != out[k][y+'_action'] for k in rows)

    pooled = {m: average(m, out) for m in losses}
    equal = {m: mean(average(m, rows) for rows in sources.values()) for m in losses}
    summary = index(read(folder/'summary.csv'), 'model')
    for m in losses:
        r = summary.pop((m,))
        same(r['mean_pp'], pooled[m], m)
        same(r['source_pp'], equal[m], m)
        if m in MODELS:
            check(int(r['changed_vs_A']) == changed('A', m, out) and
                  int(r['severe_vs_A']) == sum(losses[m][k]-losses['A'][k] >= 1 for k in out), m)
    check(not summary, 'extra models')

    def contrasts(y):
        d = {x+z: y[x]-y[z] for x, z in [*PAIRS, 'QX', 'PW']}
        d.update(interaction=d['VX']-d['BW'], common_interaction=d['VF']-d['DE'],
                 permutation_interaction=d['QX']-d['PW'], calibration_difference=d['VX']-d['VF'])
        return d

    effects = index(read(folder/'effects.csv'), 'scope', 'contrast')
    weighted = contrasts(equal)
    for scope, rows in [('all', out), *sources.items()]:
        for name, value in contrasts({m: average(m, rows) for m in losses}).items():
            row = effects.pop((scope, name))
            check(int(row['traces'])*2 == len(rows), scope)
            same(row['gain_pp'], value, (scope, name))
            if scope == 'all':
                same(row['source_equal'], weighted[name], name)
            if name in PAIRS:
                x, y = name
                diff = [losses[x][k]-losses[y][k] for k in rows]
                counts = (changed(x, y, rows), sum(t > 0 for t in diff),
                          sum(t < 0 for t in diff), sum(t <= -1 for t in diff))
                check(tuple(int(row[f]) for f in ('changed','wins','losses','severe')) == counts,
                      (scope, name))
    check(not effects, 'extra contrasts')

    draws = index(read(folder/'draws.csv'), 'draw')
    previous = index(read(split+'_draws.csv'), 'model')
    check(len(draws) == 200, 'draw count')
    for j in range(1, 201):
        r = draws[str(j),]
        same(r['PW'], float(previous[f'P{j:03}',]['mean_pp']) - pooled['W'], j)
        same(r['interaction'], float(r['QX'])-float(r['PW']), j)
        if j in (1, 200):
            m = f'Q{j:03}'
            same(r['QX'], pooled[m]-pooled['X'], m)
            same(r['QX_source'], equal[m]-equal['X'], m)
    mc = index(read(folder/'mc.csv'), 'contrast')
    d = contrasts(pooled)
    for name, target in dict(QX=d['QX'], PW=d['PW'], interaction=d['permutation_interaction'],
                             QX_source=weighted['QX']).items():
        values = [float(r[name]) for r in draws.values()]
        row = mc.pop((name,))
        same(mean(values), target, name)
        same(row['mean'], mean(values), name)
        same(row['mc_se'], stdev(values)/math.sqrt(len(values)), name)
        check(int(row['positive']) == sum(t > 0 for t in values)
              and int(row['repetitions']) == len(values), name)
    check(not mc, 'extra MC rows')
    print(split, 'verified', len(out), 'contexts, 220 effects, 200 draws, 4 MC estimates',
          f"VX {d['VX']:+.9f}, interaction {d['interaction']:+.9f}, QX {d['QX']:+.9f}")


if __name__ == '__main__':
    anchors = index((r for r in read('audit.csv') if r['model'] == 'B'), 'split', 'trace_id', 'ratio')
    fits = index(read(OUT/'fits.csv'), 'split', 'held')
    known = {}
    for field in ('source', 'fold'):
        verify(field, anchors, fits, known)
    check(not anchors and not fits, 'extra anchor or fit rows')
