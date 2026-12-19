"""Verify public B18 decisions and matched adoption controls using the standard library.

The public margins determine the gate. Their fitted values and the bootstrap
intervals require a separate numerical audit and are not reconstructed here.
"""
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'reports'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(actual, expected, key):
    require(math.isclose(float(actual), expected, abs_tol=1e-11, rel_tol=1e-11),
            f'{key}: {actual} != {expected}')


def table(filename, *fields):
    rows = {}
    with (ROOT / filename).open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            key = tuple(row[f] for f in fields)
            require(key not in rows, f'{filename}: duplicate {key}')
            rows[key] = row
    return rows


def matched(record, samples, sizes):
    # A uniformly chosen subset of k among m rows includes each with probability k/m.
    groups = defaultdict(list)
    for source, ratio, role, take, gain in samples:
        key = (source,) if record['strata'] == 'source' else (source, ratio, role)
        groups[key].append((take, gain))
    actual, random, source_delta = [], [], []
    mixed_groups = mixed_rows = 0
    for key, rows in groups.items():
        k = sum(take for take, _ in rows)
        if 0 < k < len(rows):
            mixed_groups += 1
            mixed_rows += len(rows)
        observed = math.fsum(g for take, g in rows if take)
        expected = k * math.fsum(g for _, g in rows) / len(rows)
        actual.append(observed)
        random.append(expected)
        source_delta.append((observed - expected) / sizes[key[0]])
    n = sum(sizes.values())
    a, b = math.fsum(actual) / n, math.fsum(random) / n
    label = (record['base'], record['strata'])
    counts = dict(discord=len(samples), adopted=sum(v[3] for v in samples),
                  mixed_groups=mixed_groups, mixed_rows=mixed_rows)
    for field, value in counts.items():
        require(int(record[field]) == value, f'{label}: {field} != {value}')
    gains = dict(actual_gain=a, random_gain=b, selection_gain=a-b,
                 source_equal_selection=math.fsum(source_delta) / len(sizes))
    for field, value in gains.items():
        close(record[field], value, (label, field))
    lo, hi = float(record['lo']), float(record['hi'])
    require(math.isfinite(lo) and math.isfinite(hi) and lo <= hi, f'{label}: invalid interval')
    print(*label, f"adopted {counts['adopted']}/{len(samples)}",
          f'gain {a:+.9f}, random {b:+.9f}, selection {a-b:+.9f}')
    return a


def main():
    keys = ('trace_id', 'ratio')
    old = table('matrix_control/source/oof.csv', *keys)
    ref = table('robust_mix/oof.csv', *keys)
    out = table('selective/oof.csv', *keys)
    pairs = table('selective/pairs.csv', *keys, 'base')
    checks = table('selective/matched.csv', 'base', 'strata')
    require(len(out) == 6570 and old.keys() == ref.keys() == out.keys(), 'B18 coverage')
    traces = {t for t, _ in out}
    require(len(traces) == 3285 and all((t, r) in out for t in traces for r in ('0.001', '0.1')),
            'unpaired traces')
    sizes = Counter(r['source'] for r in out.values())
    require(len(sizes) == 10, 'source coverage')
    require(set(checks) == {(b, s) for b in 'VC' for s in ('source', 'detail')}, 'controls')
    samples = defaultdict(list)
    for key, row in out.items():
        source = row['source']
        for field in ('source', 'fold'):
            require(row[field] == old[key][field] == ref[key][field], f'{key}: {field}')
        action = {m: int(row[m+'_action']) for m in 'AVCWFGKR'}
        costs = {}
        for m, j in action.items():
            pp = float(row[m+'_pp'])
            require(0 <= j < 18 and 0 <= pp <= 100, f'{key}: invalid {m}')
            close(pp, costs.setdefault(j, pp), (key, m, j))
        for record, models in ((old[key], 'AVCW'), (ref[key], 'AVWR')):
            for m in models:
                require(action[m] == int(record[m+'_action']), f'{key}: {m} differs from reference')
                close(row[m+'_pp'], float(record[m+'_pp']), (key, m))
        a, v, w = (action[m] for m in 'AVW')
        require(action['F'] == (v if v == w else a), f'{key}: F')
        for base, gate in [('V', 'G'), ('C', 'K')]:
            start = action[base]
            take = False
            if start != w:
                item = pairs.pop((*key, base))
                require(item['source'] == source, f'{key}: wrong source')
                margins = [float(item[f'margin_{i}']) for i in range(9)]
                require(all(map(math.isfinite, margins)), f'{key}: nonfinite margin')
                take = min(margins) > 0
                require(int(item['adopt']) == int(take), f'{key}: {base} sign')
                role = 'W_only' if start == a else 'base_only' if w == a else 'both'
                samples[base].append((source, key[1], role, take, costs[start] - costs[w]))
            require(action[gate] == (w if take else start), f'{key}: {gate}')
    require(not pairs, 'extra margin rows')
    for base, gate in [('V', 'G'), ('C', 'K')]:
        observed = math.fsum(float(r[base+'_pp']) - float(r[gate+'_pp'])
                             for r in out.values()) / len(out)
        for strata in ('source', 'detail'):
            close(matched(checks[base, strata], samples[base], sizes), observed, (base, gate))
    print('B18 verified', len(out), 'contexts,', sum(map(len, samples.values())),
          'disagreements,', len(checks), 'matched controls')


if __name__ == '__main__':
    main()
