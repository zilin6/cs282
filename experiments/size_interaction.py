"""Post-hoc B14 difference of differences on the same traces and training draws."""
from pathlib import Path
import argparse
import numpy as np
from capacity import read
from residual_cv import interval, write, check
from size_shift import CBS, REPS, TERMS


def run(out):
    paired = read(out/'paired.csv')
    check(len(paired) == 6570 and all(a['trace_id'] == b['trace_id'] and a['source']==b['source']
          for a, b in zip(paired[::2], paired[1::2])), 'unpaired data')
    records = []
    draws = read(out/'repeats.csv')
    for scope in ('all', 'source_'+CBS, 'other_589'):
        terms = TERMS[4:]
        keep = [r for r in paired if scope=='all' or (scope=='other_589') == (r['source'] != CBS)]
        diff = np.array([[float(r['W_'+t])-float(r['V_'+t]) for t in terms] for r in keep])
        g = diff.reshape(-1, 2, len(terms)).mean(1)
        ci = interval(g)
        def by_model(m):
            return np.array([[float(r[k]) for k in terms] for r in draws
                             if r['scope']==scope and r['model']==m])
        samples = by_model('W')-by_model('V')
        np.testing.assert_allclose(samples.mean(0), g.mean(0), atol=1e-13)
        for j, t in enumerate(terms):
            records.append(dict(scope=scope, term=t, W_minus_V=g[:, j].mean(),
                                lo=ci[0, j], hi=ci[1, j], mc_se=samples[:, j].std(ddof=1)/np.sqrt(REPS)))
    write(out/'interaction.csv', records)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    run(cli.parse_args().out)
