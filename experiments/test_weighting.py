"""Synthetic checks for the B6 weighting interpretation and path decomposition."""
import unittest
import numpy as np
from weighting import weight_targets, decompose, MODELS
from direction import fit_step


class Tests(unittest.TestCase):
    def test_factorization(self):
        r = np.array([[0., 1.], [1., 0.], [0., 0.], [0., 3.], [0., 0.]])
        w = np.array([1., 3., 123., 4., 42.])
        c = w[:, None] * r
        (p, g, v, f), _, ok, groups = weight_targets(r, c, np.array([0, 0, 0, 1, 2]))
        np.testing.assert_array_equal(groups, [2, 2, 2, 4, 1])
        np.testing.assert_array_equal(ok, [True, True, False, True, False])
        np.testing.assert_allclose(p, r)
        np.testing.assert_allclose(g, r*groups[:, None])
        np.testing.assert_allclose(v*groups[:, None], c)
        np.testing.assert_array_equal(f, c)
        c[0, 0] = 1.
        with self.assertRaises(AssertionError):
            weight_targets(r, c, np.array([0, 0, 0, 1, 2]))

    def test_scaling_cancels(self):
        rng = np.random.default_rng(282)
        x = rng.normal(size=(52, 8))
        s, r = rng.uniform(size=(2, 52, 5))
        c = r * 0.024
        f = fit_step('F', x[:-4], s[:-4], c[:-4], r[:-4], x[-4:])
        p = fit_step('P', x[:-4], s[:-4], c[:-4], r[:-4], x[-4:])
        np.testing.assert_allclose(f, p, atol=1e-13)

    def test_known_effects(self):
        # A capacity bonus of 2, a within-group cost of 1 and a step bonus of 5.
        r = dict(zip(MODELS, [10, 10, 8, 11, 9, 5, 3, 6, 4]))
        e = decompose(r)
        self.assertEqual((e['capacity'], e['within'], e['step'], e['total']), (2, -1, 5, 6))
        # An interaction of 4 only when both weighting components are active.
        r['D'] -= 4
        r['F'] -= 4
        e = decompose(r)
        self.assertEqual((e['capacity'], e['within'], e['step'], e['total']), (4, 1, 5, 10))


if __name__ == '__main__':
    unittest.main()
