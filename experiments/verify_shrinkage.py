"""Public B15 checks, using only Python's standard library.

The public ledger validates decisions and point estimates. Verifying all inner
cutoffs or the numerical fits requires check_shrinkage.py and development inputs.
"""
from collections import Counter, defaultdict
from itertools import combinations, product
import math

from verify_decisions import ROOT, read, require, same, verify


FOLDER = ROOT/'shrinkage'
BASE = ROOT/'matrix_control/source'
MODELS = 'AVWHTD'
PAIRS = 'VH WH DT VT WT HT AV AW AH AT AD VW'.split()


def indexed(path, fields, expected):
    rows = read(path)
    out = {tuple(r[k] for k in fields.split()): r for r in rows}
    require(len(out) == len(rows) and set(out) == set(expected), f'wrong keys in {path}')
    return out


def fits_and_selection(sizes):
    n = sum(sizes.values())
    omit = [(s, '') for s in sizes] + list(combinations(sorted(sizes), 2))
    fits = indexed(FOLDER/'fits.csv', 'omit_1 omit_2 model',
                   [(a, b, m) for a, b in omit for m in 'VW'])
    old = {(r['held'], r['model']): r for r in read(BASE/'fits.csv')}
    for (a, b, m), r in fits.items():
        same(r['train_sources'], len(sizes)-1-bool(b))
        same(r['train_traces'], (n-sizes[a]-sizes.get(b, 0))//2)
        for k in ('penalty', 'tau'):
            same(r[k], fits[a, b, 'V'][k])
        require(0 <= float(r['kkt']) < 1e-10 and float(r['raw_rms']) > 0, 'invalid fit')
        if not b:
            for k in ('tau', 'penalty', 'raw_rms'):
                same(r[k], old[a, m][k])
    selection = indexed(FOLDER/'selection.csv', 'held_source', [(s,) for s in sizes])
    coefficients = {}
    for (source,), r in selection.items():
        same(r['held_traces'], sizes[source]//2)
        same(r['inner_traces'], (n-sizes[source])//2)
        beta = dict(V=0., W=1., H=.5, T=float(r['beta_T']), D=float(r['beta_D']))
        scores = {m: float(r['inner_'+m+'_pp']) for m in beta}
        require(0 <= beta['T'] <= 1 and int(r['candidates']) >= 2, 'invalid search range')
        require(all(0 <= y <= 100 for y in scores.values()), 'invalid inner loss')
        same(beta['D'], float(scores['W'] < scores['V']-1e-14))
        same(scores['D'], scores['W'] if beta['D'] else scores['V'])
        require(scores['T'] <= min(scores.values())+1e-12, 'inner T worse than a known candidate')
        for a, b in combinations(beta, 2):
            if beta[a] == beta[b]:
                same(scores[a], scores[b])
        coefficients[source] = beta
    return coefficients


def check_path(row, coefficients):
    # A given line is on the lower envelope over a single interval. Repeated
    # beta values must produce the same winner, with deterministic tie-breaking.
    winners, seen = {}, set()
    for key, b in coefficients.items():
        act = row[key+'_action']
        require(winners.setdefault(b, act) == act, 'same beta but different winner')
    last = None
    for b in sorted(winners):
        act = winners[b]
        if act != last:
            require(act not in seen, 'winner returns along an affine path')
            seen.add(act)
        last = act


def switches(rows, sources):
    by_scope = {'all': rows, **{'source_'+s: values for s, values in sources.items()}}
    table = indexed(FOLDER/'switches.csv', 'scope model', product(by_scope, 'HTD'))
    for (scope, model), r in table.items():
        group = by_scope[scope]
        disagree = [v for v in group if v['V_action'] != v['W_action']]
        same(r['contexts'], len(group))
        same(r['disagreed'], len(disagree))
        picked = {m: sum(v[model+'_action'] == v[m+'_action'] for v in disagree) for m in 'VW'}
        same(r['chose_V'], picked['V'])
        same(r['chose_W'], picked['W'])
        same(r['third'], len(disagree)-sum(picked.values()))


def transfer(folder, sources, pairs):
    """Recompute per-source totals as well as different aggregate estimands."""
    table = indexed(folder/'transfer.csv', 'contrast', [(p,) for p in pairs])
    detail = {(r['scope'], r['first']+r['second']): r for r in read(folder/'contrasts.csv')}
    sizes = {s: len(group) for s, group in sources.items()}
    n = sum(sizes.values())
    totals = {}
    for p in pairs:
        r = table[p,]
        a, b = p
        by_source = {}
        for s, group in sources.items():
            gains = [float(v[a+'_pp'])-float(v[b+'_pp']) for v in group]
            by_source[s] = math.fsum(gains)
            info = detail['source_'+s, p]
            same(info['gain_pp'], by_source[s]/sizes[s])
            same(info['contexts'], sizes[s])
            same(info['changes'], sum(v[a+'_action'] != v[b+'_action'] for v in group))
            same(info['large_harm'], sum(v <= -1 for v in gains))
        same(r['gain_pp'], math.fsum(by_source.values())/n)
        same(r['source_equal_pp'], math.fsum(value/sizes[s] for s, value in by_source.items())/len(sizes))
        rest = [v for s, v in by_source.items() if s != 'Tencent CBS']
        same(r['without_tencent_cbs_pp'], math.fsum(rest)/(n-sizes['Tencent CBS']))
        totals[p] = by_source
    return totals


def sensitivity(totals, sources, pairs=('VT', 'DT', 'AT')):
    """Drop evaluation rows only. Keep all other models and decisions fixed."""
    n = sum(map(len, sources.values()))
    print('Evaluation source excluded | '+' | '.join(pairs)+' (pp)')
    for excluded in sorted(sources):
        rest = n-len(sources[excluded])
        values = [math.fsum(x for s, x in totals[p].items() if s != excluded)/rest for p in pairs]
        print(excluded, *[f'{x:+.10f}' for x in values], sep=' | ')
    for p in pairs:
        cloud = totals[p]['CloudPhysics']
        total = math.fsum(totals[p].values())
        share = f'{cloud/total:.4%}' if total else 'undefined'
        print(f'CloudPhysics contribution to {p}: {cloud/n:+.10f} pp, {share} of net gain')


def main():
    reference = read(BASE/'oof.csv')
    verify(FOLDER, MODELS, ' '.join(PAIRS), reference)
    rows = read(FOLDER/'oof.csv')
    require(len({r['trace_id'] for r in rows}) == 3285, 'unexpected trace count')
    for a, b in zip(rows[::2], rows[1::2]):
        require(all(a[k] == b[k] for k in ('trace_id', 'source', 'fold')) and
                (a['ratio'], b['ratio']) == ('0.001', '0.1'), 'unpaired trace')
    sizes = Counter(r['source'] for r in rows)
    require(len(sizes) == 10, 'unexpected source count')
    coefficients = fits_and_selection(sizes)
    sources = defaultdict(list)
    for i, (r, ref) in enumerate(zip(rows, reference)):
        for m in 'AVW':
            require(r[m+'_action'] == ref[m+'_action'], f'B12 {m} decision differs at row {i}')
            same(r[m+'_pp'], ref[m+'_pp'])
        check_path(r, coefficients[r['source']])
        sources[r['source']].append(r)
    switches(rows, sources)
    totals = transfer(FOLDER, sources, PAIRS)
    print('B15 verified B12 anchors, selection consistency, fit counts, switches and transfer')
    sensitivity(totals, sources)


if __name__ == '__main__':
    main()
