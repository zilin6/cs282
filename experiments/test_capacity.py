"""Small, label-only checks for B8's nested projections and fallback behavior."""
import unittest
import numpy as np
from capacity import tables, labels, variation


class Tests(unittest.TestCase):
    def test_exact_variance_split(self):
        train = np.array([[0., 2.], [0., 4.], [0., 7.], [0., 7.]])
        groups = np.array([0, 0, 1, 1])
        lookup = tables(train, groups)
        a, b, _ = labels(train, groups, lookup)
        np.testing.assert_array_equal(a[:, 1], 5.)
        np.testing.assert_array_equal(b[:, 1], [3., 3., 7., 7.])
        stats = variation(train, groups, train, groups, lookup)
        self.assertEqual(stats['train_class_sse'], 9.)
        self.assertEqual(stats['train_between_sse'], 8.)
        self.assertEqual(stats['train_cell_sse'], 1.)

    def test_missing_cells(self):
        train = np.array([[0., 2., 3.], [2., 0., 4.]])
        group = np.array([0, 1])
        lookup = tables(train, group)
        held = np.array([[0., 1., 1.], [3., 4., 0.]])
        other = np.array([1, 0])
        coarse, fine, _ = labels(held, other, lookup)
        np.testing.assert_array_equal(coarse, fine)
        np.testing.assert_array_equal(fine[0], train[0])
        np.testing.assert_array_equal(fine[1], train.mean(0))
        stats = variation(train, group, held, other, lookup)
        self.assertEqual((stats['missing_class'], stats['missing_cell']), (1, 2))

    def test_common_shift(self):
        rng = np.random.default_rng(282)
        train = rng.random((40, 3))
        held = rng.random((12, 3))
        g, h = np.arange(40) % 2, np.arange(12) % 2
        def result(t, v):
            return variation(t, g, v, h, tables(t, g))
        original = result(train, held)
        shifted = result(train + rng.normal(size=(40, 1)), held + rng.normal(size=(12, 1)))
        for key, value in original.items():
            self.assertAlmostEqual(value, shifted[key])


if __name__ == '__main__':
    unittest.main()
