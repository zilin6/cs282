"""Small checks for B14 sampling, held-source isolation and gain maximization."""
import unittest
import numpy as np

from robust_mix import criterion, distribution_gains
from shrinkage import fit, select
from size_shift import subset, parts


class TransferTests(unittest.TestCase):
    def test_large_group_has_both_sources_at_fixed_size(self):
        src = np.array(['a']*80+['b']*20)
        fold = np.arange(100) % 5
        tr, va = subset(src, fold, 'a', 2, np.random.default_rng(282))
        self.assertFalse((tr & va).any())
        self.assertFalse(tr[fold == 2].any())
        self.assertEqual((tr.sum(), (src[tr] == 'a').sum()), (20, 16))

    def test_swap_preserves_overlap(self):
        src = np.array(['a']*80+['b']*20)
        fold = np.arange(100) % 5
        tr, va = subset(src, fold, 'b', 2, np.random.default_rng(282))
        self.assertFalse((tr & va).any())
        self.assertTrue(tr[(fold != 2) & (src != 'b')].all())
        self.assertFalse(tr[src == 'b'].any())

    def test_singleton_no_op(self):
        src = np.array(['a']*19+['b'])
        fold = np.arange(20) % 5
        tr, _ = subset(src, fold, 'b', 4, np.random.default_rng(282))
        np.testing.assert_array_equal(tr, fold != 4)
        observed = parts(4., 3., 1., 2.)
        np.testing.assert_allclose(observed[4:], [2., 1., 2., -1.])

    def test_no_label_leak(self):
        rng = np.random.default_rng(282)
        data = {'source': np.repeat(list('abc'), 16), 'x': rng.normal(size=(48, 7)),
                'risk': rng.random((48, 4)), 'c': rng.random((48, 4))}
        mat = rng.random((4, 4))
        first, _ = fit(data, mat, ('a', 'b'))
        data['c'][:32] = rng.normal(size=(32, 4))*10000
        second, _ = fit(data, mat, ('a', 'b'))
        for name in ('a', 'b'):
            np.testing.assert_array_equal(first[name], second[name])

    def test_affine_third_winner_and_tie(self):
        s = np.array([[0., .3, 1.]])
        h = np.array([[[0., 0., 0.], [1., 0., -1.]]])
        regret = np.array([[4., 0., 2.]])
        beta, row = select(s, h, regret, regret)
        self.assertAlmostEqual(beta['T'], .5)
        self.assertEqual(beta['D'], 1.)
        self.assertEqual(row['inner_T_pp'], 0.)
        flat, _ = select(s, h, regret, regret*0)
        self.assertEqual((flat['T'], flat['D']), (0., 0.))

    def test_trace_and_source_disagreement(self):
        src = np.array(['major']*10+['small']*2)
        gain = np.array([1.]*10+[-2.]*2)
        out = distribution_gains(src, gain)
        self.assertEqual((out['trace_gain'], out['source_gain'], out['worst']), (.5, -.5, -.5))

    def test_brute_force(self):
        rng = np.random.default_rng(282)
        for _ in range(8):
            s, v, w = rng.normal(size=(3, 18, 5))
            loss = rng.uniform(size=(18, 5))
            src = np.repeat(list('abc'), [12, 4, 2])
            steps, gains, idx = criterion(s, src, loss, v, w)
            x, d = s+v, w-v
            i, j = np.triu_indices(5, 1)
            roots = (x[:, j]-x[:, i])/(d[:, i]-d[:, j])
            cuts = np.unique(np.r_[0., roots[(roots > 0) & (roots < 1)], 1.])
            grid = np.r_[cuts, (cuts[1:]+cuts[:-1])/2]
            baseline = loss[np.arange(len(s)), s.argmin(1)]
            def actual(t):
                choice = (x+t*d).argmin(1)
                return list(distribution_gains(src, baseline-loss[np.arange(len(s)), choice]).values())
            best = np.max([actual(t) for t in grid], axis=0)
            for col, name in enumerate('TSR'):
                np.testing.assert_allclose(actual(steps[idx[name]]), gains[idx[name]], atol=1e-12)
                self.assertAlmostEqual(best[col], gains[idx[name], col])


if __name__ == '__main__':
    unittest.main()
