"""Synthetic tests only. No experiments, external weights, or new trace files."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import residual as r
import train as t
import numpy as np


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def synthetic():
    # Sparse winner classes, two scale regimes, both capacities per trace.
    rows = []
    rng = np.random.default_rng(282)
    for i in range(19):
        split = 'train' if i < 11 else ('val' if i < 16 else 'test')
        for index, ratio in enumerate(t.RATIOS):
            row = dict(trace=f'id{i:02}', source='B' if i % 3 == 0 else 'A', ratio=ratio,
                       split=split, requests=500000, objects=110000, capacity=[110, 11000][index],
                       switch_at=100000, prefix_misses=70000, fifo_misses=180000 + 20000 * index)
            x = rng.normal(size=73)
            x[0], x[1], x[2], x[-1] = (i % 3) - 1, index, 7, 100000
            m = rng.integers(180000, 210000, t.K)
            m[[2, 6, 11][i % 3]] = 130000
            m[14] = 140000 + index * 10000
            row.update(dict(zip(t.XCOLS, x)))
            row.update(dict(zip(t.MCOLS, m)))
            rows.append(row)
    return rows


def fake_public(rows, x):
    # A fixed risk for exercising the public-score handoff, no LightGBM loading.
    p = np.full((len(x), t.K), 1 / t.K)
    risk = np.broadcast_to(np.arange(t.K) / 50, p.shape).copy()
    return p, risk, [dict(trace=z['trace'], ratio=z['ratio']) for z in rows]


class Tests(unittest.TestCase):
    def test_identity_and_target(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(28, 6))
        c = rng.uniform(size=(28, t.K))
        c[np.arange(len(c)), np.arange(len(c)) % 3] = 0
        pars = t.training_info(x, c)
        z = t.design(x, pars)
        bm, d = r.targets(c, pars)
        for k in range(3):
            rows = c.argmin(1) == k
            np.testing.assert_allclose(d[rows].mean(0), 0, atol=1e-15)
            np.testing.assert_allclose(bm[rows][0], c[rows].mean(0))
        u = r.center(d)
        np.testing.assert_allclose(u.mean(1), 0, atol=1e-15)
        np.testing.assert_allclose(r.center(c) - r.center(bm), u, atol=1e-15)
        for lam in t.GRID['direct_ridge']:
            full, comp, delta = [r.ridge(z, y, lam) for y in (c, bm, d)]
            self.assertLess(r.identity_error(full, comp, delta), 1e-12)
            np.testing.assert_allclose(r.center(delta), r.ridge(z, u, lam), atol=1e-12)
            with self.assertRaisesRegex(ValueError, 'additivity'):
                r.identity_error(full, comp, delta + .1)
        # Even with the same lambda, pM and H(M[Y]) are different predictors.
        pars['linear'] = t.fit_linear('linear', z, c, pars['seen'], .1)
        self.assertFalse(np.allclose(r.linear_risk(z, pars), z @ r.ridge(z, bm, .1)))

    def test_tuning_validation_only_and_ties(self):
        rows = [a for a in synthetic() if a['split'] != 'test']
        x = np.array([[a[k] for k in t.XCOLS] for a in rows])
        tr = np.array([a['split'] == 'train' for a in rows])
        c = t.costs(rows)[2]
        pars = t.training_info(x[tr], c[tr])
        z = t.design(x[tr], pars)
        _, d = r.targets(c[tr], pars)
        for a in rows:
            if a['split'] == 'val':
                for k in t.MCOLS:
                    a[k] = 150000
        with mock.patch.object(r, 'ridge', wraps=r.ridge) as calls:
            lam, tuning = r.tune(rows, x, .1)
        self.assertEqual(lam, max(t.GRID['direct_ridge']))
        self.assertEqual(sum(a['selected'] for a in tuning), 1)
        self.assertEqual(len(calls.call_args_list), len(t.GRID['direct_ridge']))
        for call in calls.call_args_list:
            np.testing.assert_allclose(call.args[0], z)
            np.testing.assert_allclose(call.args[1], r.center(d))

    def test_mse_and_trace_diagnostics(self):
        rows = [z for z in synthetic() if z['split'] == 'test']
        for row in rows:
            for k in t.MCOLS:
                row[k] = 210000
            row['m0'], row['m1'] = 140000, 141000
        c = t.costs(rows)[2]
        # First source A has two traces with lower MSE but a worse decision.
        # B has one trace with a perfect correction and no change in decision.
        before = 3 * c + 4.
        after = c.copy()
        for i, row in enumerate(rows):
            if row['source'] == 'A':
                after[i, 0] = 2 * c[i, 1]
        risk = {k: before for k in r.NAMES}
        risk['linear_residual'] = after
        actions = {k: a.argmin(1) for k, a in risk.items()}
        with tempfile.TemporaryDirectory(dir=t.HERE) as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            r.report(rows, risk, actions, out, nboot=100)
            contrasts = {v['scope']: v for v in read(out / 'contrasts.csv') if v['contrast'] == 'residual'}
            all_ = contrasts['all']
            self.assertEqual([int(all_[k]) for k in ('wins', 'ties', 'losses', 'changes', 'harmful',
                                                     'mse_down', 'mse_down_harmful')], [0, 1, 2, 4, 4, 6, 4])
            self.assertAlmostEqual(float(all_['gain_pp']), -.2 * 2 / 3)
            self.assertAlmostEqual(float(contrasts['macro']['gain_pp']), -.1)
            self.assertAlmostEqual(float(contrasts['macro']['hi']), -.1)
            self.assertAlmostEqual(float(contrasts['macro']['lo']), -.1)
            self.assertEqual(int(contrasts['0.001']['mse_down_harmful']), 2)
            self.assertEqual(int(contrasts['A']['mse_down_harmful']), 4)
            self.assertEqual(float(contrasts['B']['gain_pp']), 0.)
            self.assertGreater(float(all_['centered_mse_gain']), 0.)
            summary = {v['model']: v for v in read(out / 'summary.csv') if v['scope'] == 'all'}
            self.assertAlmostEqual(float(summary['linear']['centered_mse']),
                                   float(np.mean((2 * r.center(c)) ** 2)))

    @mock.patch.object(t, 'check_artifacts', return_value={'test': 'synthetic'})
    @mock.patch.object(t, 'public_predict', side_effect=fake_public)
    def test_fit_score_and_locks(self, public, _release):
        with tempfile.TemporaryDirectory(dir=t.HERE) as tmp, contextlib.redirect_stdout(io.StringIO()):
            d = Path(tmp)
            main, out = d / 'main', d / 'residual'
            dev, dataset = d / 'dev.csv', d / 'data.csv'
            rows = synthetic()
            t.save(dev, [z for z in rows if z['split'] != 'test'])
            t.fit_stage(dev, main, False, False, 1)
            r.fit(dev, out, main)
            self.assertFalse((out / 'choices.csv').exists())
            self.assertFalse(dataset.exists())
            public.assert_not_called()
            a = json.loads((main / 'lock.json').read_text())
            b = json.loads((out / 'lock.json').read_text())
            self.assertEqual(a['selected']['linear'], b['selected']['linear'])
            self.assertEqual(a['selected']['direct_ridge'], b['selected']['class_ridge'])
            self.assertLess(b['max_coefficient_identity_error'], 1e-11)
            self.assertEqual(b['main_lock_sha256'], t.digest(main / 'lock.json'))
            with self.assertRaisesRegex(ValueError, 'already frozen'):
                r.fit(dev, out, main)
            with self.assertRaises(FileNotFoundError):
                r.score(dataset, out, main)
            t.save(dataset, rows)
            t.score_stage(dataset, main)
            public.assert_called_once()
            # Reject tampering before choosing anything, including changed main decisions.
            for path in (out / 'tuning.csv', out / 'locked.npz', main / 'choices.csv',
                         main / 'scores.npz', main / 'locked.npz'):
                saved = path.read_bytes()
                path.write_bytes(saved + b'x')
                with self.assertRaisesRegex(ValueError, 'changed file'):
                    r.score(dataset, out, main)
                path.write_bytes(saved)
            self.assertFalse((out / 'choices.csv').exists())
            original = t.load
            checks = []

            def guarded(path, splits, *, with_costs):
                if 'test' in splits and with_costs:
                    self.assertTrue((out / 'choices.csv').is_file())
                    checks.append(True)
                return original(path, splits, with_costs=with_costs)

            with mock.patch.object(t, 'load', side_effect=guarded):
                r.score(dataset, out, main)
            public.assert_called_once()
            self.assertEqual(checks, [True])
            manifest = json.loads((out / 'score_manifest.json').read_text())
            self.assertLess(manifest['max_prediction_identity_error'], 1e-10)
            self.assertEqual(manifest['dataset_sha256'], t.digest(dataset))
            for file, digest in manifest['files'].items():
                self.assertEqual(t.digest(out / file), digest)
            main_rows, choices = read(main / 'choices.csv'), read(out / 'choices.csv')
            self.assertEqual(len(choices), 6)
            for k in ('trace', 'ratio', 'linear', 'direct_ridge', 'published'):
                self.assertEqual([v[k] for v in main_rows], [v[k] for v in choices])
            with np.load(out / 'scores.npz') as scores:
                for k in r.NAMES:
                    np.testing.assert_array_equal(scores[k].argmin(1), [int(v[k]) for v in choices])
            with self.assertRaisesRegex(ValueError, 'already complete'):
                r.score(dataset, out, main)


if __name__ == '__main__':
    unittest.main(verbosity=2)
