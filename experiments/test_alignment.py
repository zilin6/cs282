"""Small numerical and design checks for B18 through B21. No project data required."""
import unittest

import numpy as np

from alignment import blocked, local_loss
from projection import project, simplex
from recenter import targets
from selective import decisions, matched, roles


class SelectiveTests(unittest.TestCase):
    def test_third_action_allowed_tie_rejected(self):
        risks = np.array([[[3, 2, 0], [4, 1, 0]], [[3, 2, 1], [2, 2, 1]]])
        a, margin = decisions(risks, np.array([0, 0]), np.array([1, 1]))
        np.testing.assert_array_equal(a, [1, 0])
        np.testing.assert_array_equal(margin, [[1, 3], [1, 0]])

    def test_roles_disjoint(self):
        got = roles(np.zeros(4), np.array([0, 1, 1, 2]), np.array([1, 0, 2, 2]))
        self.assertEqual(list(got), ['only_full', 'only_base', 'both_different', 'agree'])

    def test_empty_strata_and_reweighted_bootstrap(self):
        values = np.array([5., -1., 9.])
        used = np.array([1., 0., 1.])
        counts = np.array([[1, 1, 1], [2, 1, 0], [0, 0, 1]])
        value, rates = matched(values, used, np.array(['a', 'a', 'b']), counts)
        np.testing.assert_allclose(value, [3., 4., 0.])
        np.testing.assert_allclose(rates[1], [2/3, 2/3, 0.])


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.c = np.array([[0., 1., 3.], [2., 0., 1.], [0., 3., 2.], [4., 0., 2.],
                           [0., 3., 7.], [3., 2., 0.], [0., 2., 1.], [4., 0., 3.]])
        self.source = np.repeat(list('aaab'), 2)
        self.keys = np.array([[.5, .3, .1, .4], [.1, .2, .3, .4]])
        self.mat = np.ones((3, 3))-.75*np.eye(3)

    def test_only_pairs_with_same_two_winners_and_source_exchange(self):
        b, donors, counts = blocked(self.c, self.source, self.keys)
        np.testing.assert_array_equal(donors, [[1, 0, 2, 3], [0, 1, 2, 3]])
        np.testing.assert_array_equal(sorted(counts), [1, 1, 2])
        np.testing.assert_allclose(b[:2], (self.c[:2]+self.c[2:4])/2)
        np.testing.assert_array_equal(b[4:], self.c[4:])

    def test_placement_averages_and_affine_contrast(self):
        b, donors, _ = blocked(self.c, self.source, self.keys)
        v = self.mat[:, self.c.argmin(1)].T
        t = targets(self.c, v, b, donors)
        np.testing.assert_allclose(t[:, :, 4:].mean(2), b)
        np.testing.assert_allclose(t[:, :, 3]-t[:, :, 0], t[:, :, 2]-t[:, :, 1])

    def test_weighted_loss_invariant_to_row_shifts(self):
        rng = np.random.default_rng(426)
        q = rng.dirichlet(np.ones(5), 10)
        err = rng.normal(size=(10, 5, 4))
        shifted = err+rng.normal(size=(10, 1, 4))
        np.testing.assert_allclose(local_loss(err, q), local_loss(shifted, q))

    def test_projection_and_permutation_commute(self):
        b, donor, _ = blocked(self.c, self.source, self.keys)
        z, j, info = project(self.c, b, self.source, self.mat)
        self.assertGreater(info['violations'], 0)
        self.assertGreater(info['max_clip_mean_error'], 0.)
        self.assertLess(info['max_mean_error'], 1e-14)
        self.assertEqual(info['projected_violations'], 0)
        order = (2*donor[0, :, None]+np.arange(2)).ravel()
        p, clip, _ = project(self.c[order], b, self.source, self.mat)
        np.testing.assert_allclose(z[order], p)
        np.testing.assert_allclose(j[order], clip)
        np.testing.assert_allclose(z[4:], self.mat[:, self.c[4:].argmin(1)].T)

    def test_simplex_zero_budget_and_unchanged_columns(self):
        d = np.array([[-1., 0., 2.], [3., 0., 1.]])
        u = simplex(d, np.array([2., 0., 3.]))
        np.testing.assert_array_equal(u, [[0., 0., 2.], [2., 0., 1.]])
        np.testing.assert_array_equal(simplex(u, u.sum(0)), u)

    def test_simplex_optimality(self):
        rng = np.random.default_rng(282)
        d = rng.normal(size=(29, 9))
        d += .3-d.mean(0)
        u = simplex(d, d.sum(0))
        self.assertTrue((u >= 0).all())
        np.testing.assert_allclose(u.sum(0), d.sum(0))
        for col in range(d.shape[1]):
            positive = u[:, col] > 0
            theta = d[positive, col]-u[positive, col]
            np.testing.assert_allclose(theta, theta[0])
            self.assertTrue((d[~positive, col] <= theta[0]+1e-13).all())


if __name__ == '__main__':
    unittest.main()
