"""B10/B12 tests using small synthetic regression problems only."""
import unittest
import numpy as np

from direction import softmin, temperature, transform
from local_ridge import solve
from matrix_control import class_only, correct
from ridge_supervision import targets


class Tests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(282)
        n, k = 70, 4
        self.x = rng.normal(size=(n, 6))
        self.s = rng.random((n, k))
        self.c = rng.random((n, k))
        self.c -= self.c.min(1, keepdims=True)
        self.mat = rng.uniform(size=(k, k))
        self.group = np.arange(n) % 2

    def test_original_matrix_columns(self):
        s = self.s[:-10]
        y = self.c[:-10].argmin(1)
        tau = temperature(s)
        q = softmin(s, tau)
        z, v = transform(self.x[:-10], self.x[-10:])
        result = class_only(z, v, s, y, self.s[-10:], q, tau, self.mat)
        t = np.eye(4)[y]@self.mat.T
        for name, (a, _) in zip('UW', result):
            ref, _ = correct(z, v, s, t, self.s[-10:], q, tau, name)
            np.testing.assert_array_equal(a, ref)

    def test_projection_adds_before_scaling(self):
        z, _ = transform(self.x, self.x[:1])
        q = softmin(self.s, temperature(self.s))
        author = self.mat[:, self.c.argmin(1)].T
        mean = targets(self.c, self.group)['C']
        components = (author-self.s, mean-author, self.c-mean)
        def fitted(t):
            return solve(z, t, q, 'W')[0]
        np.testing.assert_allclose(sum(map(fitted, components)), fitted(self.c-self.s), atol=1e-11)

    def test_group_averages(self):
        target = targets(self.c, self.group)
        np.testing.assert_array_equal(target['W'], self.c)
        np.testing.assert_array_equal(target['Z'], 0.)
        y = self.c.argmin(1)
        for i, label in enumerate(y):
            np.testing.assert_allclose(target['C'][i], self.c[y == label].mean(0))
            np.testing.assert_allclose(target['B'][i], self.c[(y == label) & (self.group == self.group[i])].mean(0))


if __name__ == '__main__':
    unittest.main()
