"""Source exclusion and aggregation checks on synthetic data only."""
import unittest
import numpy as np

from source_transfer import LARGEST, MODELS, fit_source, transfer
from local_ridge import fit


def toy():
    rng = np.random.default_rng(282)
    n = 120
    return dict(trace_id=np.repeat(np.arange(n//2), 2),
                source=np.repeat(['a', 'b', LARGEST], [24, 36, 60]),
                ratio=np.tile(['0.001', '0.1'], n//2),
                x=rng.normal(size=(n, 7)), risk=rng.random((n, 5)), c=rng.random((n, 5)))


class Tests(unittest.TestCase):
    def test_no_held_label_or_group_access(self):
        data = toy()
        held, expected, logs = fit_source(data, LARGEST)
        data['c'][held] = np.nan
        data['ratio'][held] = 'bad'
        _, actual, after = fit_source(data, LARGEST)
        np.testing.assert_array_equal(expected, actual)
        self.assertEqual(logs, after)
        self.assertTrue(all(z['held_traces'] == z['train_traces'] == 30 for z in logs))

    def test_matches_b9_unit_step(self):
        data = toy()
        held, result, logs = fit_source(data, 'a')
        h, _, diag = fit(data['x'][~held], data['risk'][~held], data['c'][~held], data['x'][held])
        for k in 'UW':
            np.testing.assert_array_equal(result[:, MODELS.index(k)], (data['risk'][held]+h[k]).argmin(1))
            record = next(row for row in logs if row['model'] == k)
            self.assertEqual(record['penalty'], diag[k]['penalty'])
        self.assertEqual(len({z['penalty'] for z in logs if z['model'] in 'CBW'}), 1)

    def test_duplicate_trace(self):
        data = toy()
        data['trace_id'][-2:] = data['trace_id'][0]
        with self.assertRaises(ValueError):
            fit_source(data, 'a')

    def test_distinct_aggregation_weights(self):
        # Trace gains: a=2, b=(0,-2), Tencent CBS=(3,3,3).
        source = np.repeat(['a', 'b', LARGEST], [2, 4, 6])
        pp = np.zeros((12, 5))
        pp[:, 0] = np.repeat([2., 0., 0., 3., 3., 3.], 2)
        pp[4:6, 4] = 2.
        actions = np.tile(np.arange(5), (12, 1))
        row = transfer(source, pp, actions)[0]
        self.assertEqual(row['first']+row['second'], 'AW')
        self.assertEqual(row['trace_weighted_pp'], 1.5)
        self.assertAlmostEqual(row['source_equal_pp'], 4/3)
        self.assertEqual(row['without_tencent_cbs_pp'], 0.)
        self.assertEqual((row['better_sources'], row['tied_sources'], row['worse_sources']), (2, 0, 1))


if __name__ == '__main__':
    unittest.main()
