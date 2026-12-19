"""Audit B14 public decisions, matched-size decomposition and sampling summaries.

Individual action counts do not encode draw order. Check repeat means, dispersion
and cross-scope identities. Bootstrap intervals are not regenerated.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
import math
import statistics

from verify_decisions import ROOT, read, require, same

CBS, SINGLE = 'Tencent CBS', 'Tencent Photo'
REPS = 100
TERMS = 'mixed mixed_matched out_matched out total_gap mixed_size composition out_size'.split()
RATIOS = ('0.001', '0.1')


def index(path, fields, expected):
    rows = read(path)
    result = {tuple(r[k] for k in fields.split()): r for r in rows}
    require(len(rows) == len(result) and result.keys() == set(expected), f'bad keys in {path.name}')
    return result


def observed(value, known):
    counts = {}
    for entry in value.split('|'):
        a, count, pp = entry.split(':')
        a, count, pp = int(a), int(count), float(pp)
        require(a in range(18) and 0 < count <= REPS and a not in counts and 0 <= pp <= 100,
                'invalid action/count/regret')
        same(pp, known.setdefault(a, pp))
        counts[a] = count
    require(sum(counts.values()) == REPS, 'incorrect number of decisions')
    return counts, math.fsum(n * known[a] for a, n in counts.items())/REPS


def decompose(m, mb, ob, o):
    return (m, mb, ob, o, m-o, m-mb, mb-ob, ob-o)


def paired(folder):
    rows = read(folder/'paired.csv')
    ref = ROOT/'matrix_control'
    mixed, out = read(ref/'oof.csv'), read(ref/'source/oof.csv')
    require(len(rows) == len(mixed) == len(out) == 6570, 'wrong context count')
    require(len({r['trace_id'] for r in rows}) == 3285, 'wrong trace count')
    scopes = defaultdict(list)
    for i, (row, m, o) in enumerate(zip(rows, mixed, out)):
        for key in ('source', 'trace_id', 'ratio', 'fold', 'A_pp'):
            require(row[key] == m[key] == o[key], f'B12 identity mismatch row {i}')
        require(m['A_action'] == o['A_action'], 'different author decisions')
        require(row['ratio'] == RATIOS[i % 2] and
                all(row[k] == rows[i ^ 1][k] for k in ('trace_id', 'source', 'fold')), 'broken pair')
        source, base = row['source'], float(row['A_pp'])
        known = {}
        for anchor in (m, o):
            for key in 'AMDUVCW':
                a, y = int(anchor[key+'_action']), float(anchor[key+'_pp'])
                require(a in range(18) and 0 <= y <= 100, 'invalid B12 action')
                same(y, known.setdefault(a, y))
        for model in 'VW':
            counts, loss = observed(row[model+'_observed'], known)
            gm, go = base-float(m[model+'_pp']), base-float(o[model+'_pp'])
            mb, ob = (base-loss, go) if source == CBS else (gm, base-loss)
            if source == SINGLE:
                require(counts == {int(m[model+'_action']): REPS}, 'singleton action changed')
                same(mb, ob)
            for key, value in zip(TERMS, decompose(gm, mb, ob, go)):
                same(row[model+'_'+key], value)
        for scope in ['all', 'source_'+source, 'ratio_'+row['ratio']]:
            scopes[scope].append(row)
        if source != CBS:
            scopes['other_589'].append(row)
    require(len(scopes) == 14 and len(scopes['other_589']) == 1178, 'wrong source sizes')
    print('B12 endpoints and B14 action counts, singleton and decomposition verified:', len(rows), 'rows')
    return rows[::2], scopes


def aggregates(folder, scopes):
    reps = list(map(str, range(REPS)))
    trials = index(folder/'repeats.csv', 'scope model repeat', product(scopes, 'VW', reps))
    stats = index(folder/'summary.csv', 'scope model term', product(scopes, 'VW', TERMS))
    for scope, rows in scopes.items():
        n = len(rows) if scope.startswith('ratio_') else len(rows)//2
        for m in 'VW':
            series = [trials[scope, m, r] for r in reps]
            for r in series:
                for k, x in zip(TERMS, decompose(*(float(r[k]) for k in TERMS[:4]))):
                    same(r[k], x)
                if scope == 'source_'+CBS:
                    same(r['out_size'], 0)
                elif scope.startswith('source_') or scope == 'other_589':
                    same(r['mixed_size'], 0)
                if scope == 'source_'+SINGLE:
                    same(r['composition'], 0)
            for k in TERMS:
                summary = stats[scope, m, k]
                mean = math.fsum(float(row[m+'_'+k]) for row in rows)/len(rows)
                y = [float(r[k]) for r in series]
                sd = statistics.stdev(y)
                same(summary['traces'], n)
                same(summary['gain_pp'], mean)
                same(statistics.fmean(y), mean)
                same(summary['draw_sd'], sd)
                same(summary['mc_se'], sd/math.sqrt(REPS))
                if k in ('mixed', 'out', 'total_gap'):
                    same(sd, 0)
                if n == 1:
                    require(summary['lo'] == summary['hi'] == '', 'unexpected singleton interval')
                else:
                    require(-200 <= float(summary['lo']) <= float(summary['hi']) <= 200, 'bad interval')
    sources = [key for key in scopes if key.startswith('source_')]
    for m, r, k in product('VW', reps, TERMS):
        def pool(subsets):
            return math.fsum(len(scopes[s])*float(trials[s, m, r][k]) for s in subsets)
        total = pool(['all'])
        for groups in (sources, ['source_'+CBS, 'other_589'], ['ratio_'+x for x in RATIOS]):
            same(total/6570, pool(groups)/6570)
    print('Verified', len(stats), 'summary rows and', len(trials), 'repeated evaluations across', len(scopes), 'scopes')


def sampling(folder, traces):
    src = Counter(r['source'] for r in traces)
    fold = Counter(r['fold'] for r in traces)
    groups = Counter((r['source'], r['fold']) for r in traces)
    require(src[SINGLE] == 1 and set(fold.values()) == {657} and len(fold) == 5, 'cohort changed')
    coverage = index(folder/'coverage.csv', 'source fold', groups)
    draws = index(folder/'draws.csv', 'source fold repeat',
                  ((s, f, str(i)) for s, f in groups for i in range(REPS)))
    for (s, f), held in groups.items():
        size_m, size_o = len(traces)-fold[f], len(traces)-src[s]
        size, pool = sorted((size_m, size_o))
        replacements = src[s]-held
        same_source = round(size*replacements/size_m) if s == CBS else 0
        hashes = Counter()
        for i in range(REPS):
            row = draws[s, f, str(i)]
            require(row['sampled_pool'] == ('M' if s == CBS else 'O'), 'wrong sampling side')
            same(row['held_traces'], held)
            same(row['train_traces'], size)
            same(row['same_source'], same_source)
            require(0 < float(row['tau']) < math.inf and 0 <= float(row['max_kkt']) < 1e-10, 'invalid fit')
            digest = row['train_mask_sha256']
            require(len(digest) == 64 and len(bytes.fromhex(digest)) == 32, 'invalid mask digest')
            hashes[digest] += 1
        row = coverage[s, f]
        same(row['larger_pool'], pool)
        seen, lo, hi = (int(row[k]) for k in ('seen', 'min_uses', 'max_uses'))
        require(size <= seen <= pool and 0 <= lo <= hi <= REPS and (lo > 0) == (seen == pool),
                'infeasible coverage')
        require(seen*max(1, lo) <= size*REPS <= seen*hi, 'infeasible total uses')
        if s != CBS:
            common = size_m-replacements
            require(hi == REPS and 0 <= seen-common <= len(hashes)*replacements, 'unpaired replacements')
            require((seen-common)*max(1, lo) <= replacements*REPS, 'infeasible replacement uses')
            if replacements <= 1:
                # Enumerate all masks for the singleton and two-trace sources.
                fixed = sum(1 << i for i, r in enumerate(traces) if r['fold'] != f and r['source'] != s)
                options = [1 << i for i, r in enumerate(traces) if r['fold'] == f and r['source'] != s]
                masks = {sha256((fixed | v).to_bytes((len(traces)+7)//8, 'little')).hexdigest()
                         for v in (options if replacements else [0])}
                require(hashes.keys() <= masks and seen == common+len(hashes)*replacements, 'wrong small-source mask')
        else:
            for group_n, count in [(replacements, same_source), (pool-replacements, size-same_source)]:
                require(group_n*lo <= count*REPS <= group_n*hi, 'infeasible stratified uses')
    print('Verified', len(draws), 'draw sizes, same-source counts and coverage constraints in', len(groups), 'blocks')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=ROOT/'size_shift')
    args = parser.parse_args()
    traces, scopes = paired(args.report)
    aggregates(args.report, scopes)
    sampling(args.report, traces)


if __name__ == '__main__':
    main()
