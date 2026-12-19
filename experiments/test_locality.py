"""Check the global-shape control against independent small problems."""
import unittest
import numpy as np
from direction import softmin
from local_ridge import solve
from locality import global_solution, shape_control


class Tests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(282)
        self.z = rng.normal(size=(31, 6))
        self.target = rng.normal(size=(31, 5))
        self.q = softmin(rng.normal(size=self.target.shape), .35)

    def test_dense(self):
        z, y = self.z, self.target
        t, shape, _, _ = shape_control(self.q)
        solved, info = global_solution(z, y, t, shape)
        # Explicit action-major Kronecker Hessian, without eigendecomposition.
        size = z.shape[1]*y.shape[1]
        gram = np.zeros((size, size))
        rhs = np.zeros(size)
        for x, a, trace in zip(z, y, t):
            gram += np.kron(trace*shape, np.outer(x, x))
            rhs += np.kron(trace*shape @ a, x)
        lam_n = np.trace(gram)/(z.shape[1]*(y.shape[1]-1))
        self.assertAlmostEqual(info['penalty'], lam_n/len(z))
        beta = np.linalg.solve(gram+lam_n*np.eye(size), rhs)
        np.testing.assert_allclose(solved.T.ravel(), beta, atol=1e-12, rtol=0)

    def test_constant_q(self):
        q = np.repeat(self.q[:1], len(self.q), axis=0)
        t, shape, _, _ = shape_control(q)
        got, _ = global_solution(self.z, self.target, t, shape)
        ref = solve(self.z, self.target, q, 'W')[0]
        np.testing.assert_allclose(got, ref, atol=1e-11, rtol=0)

    def test_trace_and_total(self):
        t, shape, _, _ = shape_control(self.q)
        local = np.array([np.diag(p)-np.outer(p, p) for p in self.q])
        pooled = t[:, None, None]*shape
        np.testing.assert_allclose(local.trace(axis1=1, axis2=2), t, atol=1e-14)
        np.testing.assert_allclose(pooled.trace(axis1=1, axis2=2), t, atol=1e-14)
        np.testing.assert_allclose(local.sum(0), pooled.sum(0), atol=1e-13)
        self.assertGreater(np.linalg.norm(local-pooled), .01)

    def test_shift_invariance(self):
        t, shape, _, _ = shape_control(self.q)
        got, _ = global_solution(self.z, self.target, t, shape)
        shifted, _ = global_solution(self.z, self.target+np.arange(len(t))[:, None], t, shape)
        np.testing.assert_allclose(got, shifted, atol=1e-12, rtol=0)


if __name__ == '__main__':
    unittest.main()
