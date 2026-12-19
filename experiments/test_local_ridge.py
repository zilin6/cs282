"""Synthetic invariances of the weighted least-squares objective."""
import unittest
import numpy as np
from direction import softmin
from local_ridge import metric, solve


class Tests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(282)
        self.z = rng.normal(size=(28, 5))
        self.y = rng.normal(size=(28, 4))
        self.q = softmin(rng.normal(size=self.y.shape), .6)

    def test_quadratic_form(self):
        apply, _ = metric('W', self.q)
        e = self.y
        x = (self.q*e).sum(1)
        value = np.sum(self.q * (e - x[:, None])**2)
        self.assertAlmostEqual(np.vdot(e, apply(e)), value)
        np.testing.assert_allclose(apply(e+np.arange(len(e))[:, None]), apply(e), atol=1e-14)

    def test_equal_risk(self):
        q = np.full_like(self.q, .25)
        w = [solve(self.z, self.y, q, mode)[0] for mode in 'UEW']
        for other in w[1:]:
            np.testing.assert_allclose(other, w[0], atol=1e-12)

    def test_invariant_solution(self):
        for name in 'UEW':
            w, _, _ = solve(self.z, self.y, self.q, name)
            b, _, _ = solve(self.z, self.y + np.arange(len(self.y))[:, None], self.q, name)
            np.testing.assert_allclose(w, b, atol=2e-11)
            np.testing.assert_allclose(w.sum(1), 0., atol=1e-12)

    def test_regret_bound(self):
        rng = np.random.default_rng(318)
        loss = rng.uniform(size=self.y.shape)
        errors = self.y-loss
        scaled = metric('W', self.q)[0](errors)
        variance = (errors*scaled).sum(1)
        a, b = loss.argmin(1), self.y.argmin(1)
        i = np.arange(len(loss))
        regret = loss[i, b]-loss[i, a]
        bound = (1/self.q[i, a]+1/self.q[i, b])*variance
        self.assertTrue(np.all(regret**2 <= bound+1e-12))

    def test_no_residual(self):
        for name in 'UEW':
            w, _, _ = solve(self.z, self.y*0., self.q, name)
            np.testing.assert_array_equal(w, 0.)


if __name__ == '__main__':
    unittest.main()
