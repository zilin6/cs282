"""Verify B6/B7/B8 point estimates and decisions using only public development tables."""
from collections import defaultdict
import math

from verify_decisions import ROOT, read, require, same, verify


def decisions(folder, models, pairs, reference, fixed):
    verify(folder, models, pairs, reference)
    rows = read(folder / 'oof.csv')
    for i, (r, ref) in enumerate(zip(rows, reference)):
        for k in fixed:
            require(r[k+'_action'] == ref[k+'_action'], f'B5 {k} action changed at row {i}')
            same(r[k+'_pp'], ref[k+'_pp'])
    return rows


def decompose(row):
    p, g, w, d, u, h, v, f = (float(row[k+'_pp']) for k in 'PGWDUHVF')
    parts = dict(total=p-f, step=((p-u)+(d-f))/2,
                 direction_at_P=p-d, direction_at_F=u-f,
                 capacity_at_P=((p-g)+(w-d))/2, capacity_at_F=((u-h)+(v-f))/2,
                 within_at_P=((p-w)+(g-d))/2, within_at_F=((u-v)+(h-f))/2)
    for k in ('direction', 'capacity', 'within'):
        parts[k] = (parts[k+'_at_P'] + parts[k+'_at_F']) / 2
    for suffix in ('_at_P', '_at_F', ''):
        same(parts['direction'+suffix], parts['capacity'+suffix]+parts['within'+suffix])
    same(parts['total'], parts['capacity']+parts['within']+parts['step'])
    return parts


def sensitivity(folder, rows):
    gains = [float(r['P_pp']) - float(r['F_pp']) for r in rows]
    by_trace = defaultdict(list)
    for r, gain in zip(rows, gains):
        by_trace[r['trace_id']].append(gain)
    top = set(sorted(by_trace, key=lambda t: -abs(math.fsum(by_trace[t])))[:10])
    groups = defaultdict(list)
    for r, gain in zip(rows, gains):
        groups['all'].append(gain)
        groups['A_ge_1' if float(r['A_pp']) >= 1 else 'A_lt_1'].append(gain)
        groups['abs_delta_ge_1' if abs(gain) >= 1 else 'abs_delta_lt_1'].append(gain)
        groups['top10_traces' if r['trace_id'] in top else 'without_top10_traces'].append(gain)
    table = read(folder / 'sensitivity.csv')
    require(sorted(r['subset'] for r in table) == sorted(groups), 'missing sensitivity subset')
    for r in table:
        g = groups[r['subset']]
        same(r['contexts'], len(g))
        same(r['better'], sum(d > 0 for d in g))
        same(r['worse'], sum(d < 0 for d in g))
        same(r['mean_pp'], math.fsum(g) / len(g))
        same(r['contribution_pp'], math.fsum(g) / len(gains))
        same(r['saved_sum_pp'], math.fsum(d for d in g if d > 0))
        same(r['lost_sum_pp'], -math.fsum(d for d in g if d < 0))


def gradient_shares(folder):
    """Check public share identities without reconstructing private training inputs."""
    table = read(folder / 'gradient.csv')
    groups = {(r['fold'], r['direction'], r['ratio']): r for r in table}
    require(len(groups) == len(table) == 40, 'incomplete gradient table')
    for fold in '12345':
        for base, scaled in ('PG', 'WD'):
            pairs = [(groups[fold, base, q], groups[fold, scaled, q]) for q in ('0.001', '0.1')]
            mass = [float(a['mean_weight'])*int(a['nonzero']) for a, b in pairs]
            norms = [float(a['gradient_norm_share']) for a, b in pairs]
            weighted = [g*float(a['mean_weight']) for g, (a, b) in zip(norms, pairs)]
            same(sum(norms), 1.)
            for i, (a, b) in enumerate(pairs):
                ref = groups[fold, 'P', a['ratio']]
                require(int(a['n']) == 2628 and 0 < int(a['nonzero']) <= 2628 and
                        mass[i] > 0 and 0 <= norms[i] <= 1, 'invalid gradient statistics')
                for k in ('n', 'nonzero', 'mean_weight', 'weight_share'):
                    same(a[k], ref[k])
                    same(b[k], ref[k])
                same(a['weight_share'], mass[i] / sum(mass))
                same(b['gradient_norm_share'], weighted[i] / sum(weighted))


def weighting(reference):
    folder = ROOT / 'weighting'
    rows = decisions(folder, 'APGWDUHVF', 'PF PD UF PU DF PG WD PW GD UH VF UV HF',
                     reference, 'PF')
    alpha = {(r['fold'], r['model']): float(r['alpha'])
             for r in read(ROOT / 'direction/selection.csv') if r['model'] in 'PF'}
    selection = read(folder / 'selection.csv')
    require(sorted(r['fold'] for r in selection) == list('12345'), 'wrong selection folds')
    for r in selection:
        for k in 'PF':
            same(r['alpha_'+k], alpha[r['fold'], k])
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        # Each pair uses the same affine risk direction. Once A loses it cannot
        # become optimal again at a larger step along that same line.
        fold = row['fold']
        for low, high in ('PU', 'GH', 'WV', 'DF'):
            if alpha[fold, 'P'] > alpha[fold, 'F']:
                low, high = high, low
            require(row[low+'_action'] == row['A_action'] or
                    row[high+'_action'] != row['A_action'], f'inconsistent step at row {i}')
        parts = decompose(row)
        for scope in ('all', 'fold_'+fold, 'ratio_'+row['ratio'], 'source_'+row['source']):
            groups[scope].append(parts)
    fields = set(groups['all'][0])
    seen = defaultdict(set)
    for row in read(folder / 'effects.csv'):
        scope, metric = row['scope'], row['metric']
        require(scope in groups and metric in fields and metric not in seen[scope],
                f'invalid effect {scope}/{metric}')
        seen[scope].add(metric)
        group = groups[scope]
        same(row['gain_pp'], math.fsum(r[metric] for r in group) / len(group))
    require(seen.keys() == groups.keys() and all(s == fields for s in seen.values()), 'incomplete effects')
    sensitivity(folder, rows)
    gradient_shares(folder)
    print('B6 verified both step columns and weighting decomposition')


def switches(rows, evidence):
    require(len(rows) == len(evidence), 'incomplete margin evidence')
    proposals = defaultdict(list)
    gated = set()
    for i, (r, e) in enumerate(zip(rows, evidence)):
        require(all(r[k] == e[k] for k in ('trace_id', 'ratio', 'fold')),
                f'misaligned evidence at row {i}')
        full = float(e['full_margin'])
        margins = [float(e[f'sub{j}_margin']) for j in range(1, 5)]
        require(math.isfinite(full) and full >= 0 and all(map(math.isfinite, margins)),
                f'invalid margin at row {i}')
        if r['A_action'] == r['F_action']:
            require(full == 0 and all(m == 0 for m in margins), f'nonzero self margin at row {i}')
        else:
            proposals[r['fold']].append((-full, i))
            if min(margins) > 0:
                gated.add(i)
    top = set()
    rates = {}
    for fold in sorted(set(r['fold'] for r in rows)):
        ranked = sorted(proposals[fold])  # Negative margin, then original row index.
        count = sum(i in gated for _, i in ranked)
        top.update(i for _, i in ranked[:count])
        rates[fold] = count/len(ranked) if ranked else 0.
    for i, row in enumerate(rows):
        for key, accepted in [('G', gated), ('M', top)]:
            expected = 'F' if i in accepted else 'A'
            require(row[key+'_action'] == row[expected+'_action'], f'{key} mismatch at row {i}')
    return rates


def retention(rows, rates):
    n = len(rows)
    changed = {k: sum(r[k+'_action'] != r['A_action'] for r in rows) for k in 'FG'}
    out = dict(contexts=n, F_changes=changed['F'], G_changes=changed['G'],
               retained_fraction=changed['G']/changed['F'] if changed['F'] else 0.)
    for key in ('F', 'G', 'M', 'random'):
        # Conditional inclusion probability is constant within each outer fold.
        # Threshold the harm before weighting, including for the pooled results.
        policy = 'F' if key == 'random' else key
        diffs = [(float(r['A_pp'])-float(r[policy+'_pp']),
                  rates[r['fold']] if key == 'random' else 1.) for r in rows]
        out[key+'_gain_pp'] = math.fsum(d*p for d, p in diffs)/n
        out[key+'_saved_pp'] = math.fsum(d*p for d, p in diffs if d > 0)/n
        out[key+'_lost_pp'] = math.fsum(-d*p for d, p in diffs if d < 0)/n
        out[key+'_severe'] = math.fsum(p for d, p in diffs if d <= -1)
        out[key+'_severe_loss_pp'] = math.fsum(-d*p for d, p in diffs if d <= -1)/n
    out['foregone_saved_pp'] = out['F_saved_pp'] - out['G_saved_pp']
    out['avoided_lost_pp'] = out['F_lost_pp'] - out['G_lost_pp']
    out['gain_vs_random_pp'] = out['G_gain_pp'] - out['random_gain_pp']
    out['severe_avoided_vs_random'] = out['random_severe'] - out['G_severe']
    out['severe_loss_avoided_vs_random_pp'] = out['random_severe_loss_pp'] - out['G_severe_loss_pp']
    return out


def consensus(reference):
    folder = ROOT / 'consensus'
    rows = decisions(folder, 'AFGM', 'AF AG FG MG AM', reference, 'F')
    rates = switches(rows, read(folder / 'evidence.csv'))
    groups = {'all': rows}
    for fold in rates:
        groups['fold_'+fold] = [r for r in rows if r['fold'] == fold]
    summary = read(folder / 'random.csv')
    require(sorted(r['scope'] for r in summary) == sorted(groups), 'wrong random control scopes')
    for row in summary:
        for k, value in retention(groups[row['scope']], rates).items():
            same(row[k], value)
    prob = 1.
    for r in summary:
        if r['scope'] != 'all':
            k = int(float(r['F_severe']))
            prob *= math.comb(int(r['G_changes']), k)/math.comb(int(r['F_changes']), k)
    print(f'Probability of retaining all severe harms by random retention: {prob:.6f}')
    print('B7 verified unanimity, matched margin ranking and random retention expectations')


def capacity():
    folder = ROOT / 'capacity'
    for mode in ('', 'unit'):
        previous = read(ROOT/'supervision'/mode/'oof.csv')
        decisions(folder/mode, 'ACBFKLP', 'CB BF CF KL LP KP AB AL', previous, 'CFKP')
    stats = read(folder/'variation.csv')
    selection = {(r['fold'], r['pair']): r['alpha'] for r in read(ROOT/'supervision/selection.csv')}
    counts = [0]*18
    for r in read(folder/'oof.csv'):
        counts[int(r['A_action'])] += 1
    for unit, pair in [('FIFO', 'CF'), ('pp', 'KP')]:
        rows = [r for r in stats if r['unit'] == unit]
        require(sorted(r['fold'] for r in rows) == list('12345'), 'unexpected split')
        loc = [r for r in read(folder/'local.csv') if r['unit'] == unit]
        for r in rows:
            same(r['alpha'], selection[r['fold'], pair])
            same(r['train_class_sse'], float(r['train_between_sse'])+float(r['train_cell_sse']))
            full = next(x for x in loc if x['scope'] == 'fold_'+r['fold'] and x['metric'] == 'all_actions')
            for k in ('class_sse', 'cell_sse'):
                same(full[k], r['held_'+k])
        for r in loc:
            same(r['reduction'], 1-float(r['cell_sse'])/float(r['class_sse']))
        by_action = [r for r in read(folder/'actions.csv') if r['unit'] == unit]
        require(sorted(int(r['action']) for r in by_action) == list(range(18)), 'actions missing')
        same(sum(int(r['top_two_count']) for r in by_action), 13140)
        delta = math.fsum(float(r['decrease']) for r in by_action)
        for r in by_action:
            same(r['A_count'], counts[int(r['action'])])
            require(int(r['top_two_count']) >= int(r['A_count']), 'top two mismatch')
            same(r['decrease'], float(r['class_sse'])-float(r['cell_sse']))
            same(r['share'], float(r['decrease'])/delta)
        for metric in ('all_actions', 'closest_two', 'softmax'):
            pieces = [r for r in loc if r['metric'] == metric and r['scope'] != 'all']
            whole = next(r for r in loc if r['metric'] == metric and r['scope'] == 'all')
            require(len(pieces) == 5, 'missing local errors')
            for k in ('class_sse', 'cell_sse'):
                same(whole[k], math.fsum(float(r[k]) for r in pieces))
                if metric == 'all_actions':
                    same(whole[k], math.fsum(float(r[k]) for r in by_action))
            print(unit, metric, f"{100*float(whole['reduction']):.4f}%")
    for r in read(folder/'example.csv'):
        n, m = int(r['small_n']), int(r['large_n'])
        same(r['pooled_pp'], (n*float(r['small_pp'])+m*float(r['large_pp']))/(n+m))
    print('B8 verified both step settings, variance decomposition and local error aggregates')


def main():
    reference = read(ROOT / 'direction/oof.csv')
    require(len(reference) == 6570 and len({r['trace_id'] for r in reference}) == 3285,
            'incomplete B5 reference')
    for a, b in zip(reference[::2], reference[1::2]):
        require(a['trace_id'] == b['trace_id'] and a['fold'] == b['fold'] and
                (a['ratio'], b['ratio']) == ('0.001', '0.1'), 'unpaired B5 reference')
    weighting(reference)
    consensus(reference)
    capacity()


if __name__ == '__main__':
    main()
