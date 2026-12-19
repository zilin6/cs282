"""No traffic or public model required. Run python -B experiments/test_cv.py."""
import unittest
import numpy as np
from residual_cv import train_fold, predict, group_folds, center


class TestCV(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(282)
        self.x=rng.normal(size=(64,7))
        self.x[:,-1]=2
        self.c=rng.random((64,4))
        self.c-=self.c.min(1,keepdims=True)
        self.y=self.c.argmin(1)
        self.L=rng.random((4,4))
        self.gap=center(self.c-self.L[:,self.y].T)
        self.risk=rng.random((64,4))

    def test_stratification_and_unpaired_inputs(self):
        ids=np.repeat([f'{i:04d}' for i in range(30)],2)
        src=np.repeat(['S']*11+['T']*19,2)
        ratios=np.tile(['0.001','0.1'],30)
        fold=group_folds(ids,src,ratios)
        self.assertTrue(np.all(fold[::2]==fold[1::2]))
        self.assertEqual(np.bincount(fold)[1:].tolist(), [12]*5)
        ids[0]='oops'
        with self.assertRaises(ValueError):
            group_folds(ids,src,ratios)

    def test_class_shift_does_not_change_within_component(self):
        m,_=train_fold(self.x,self.c,self.gap)
        other=self.gap+center(0.7*self.L[:,self.y].T)
        n,_=train_fold(self.x,self.c,other)
        np.testing.assert_allclose(m[3],n[3],atol=1e-12)
        self.assertGreater(np.linalg.norm(m[4]-n[4]),1e-5)
        np.testing.assert_allclose(m[2],m[3]+m[4],atol=1e-12)
        np.testing.assert_allclose(m[2][-1],self.gap.mean(0),atol=1e-12)
        np.testing.assert_allclose(m[3][-1],0,atol=1e-12)

    def test_no_within_variation(self):
        c=np.eye(4)[self.y]*-1+1
        d=center(c-self.L[:,self.y].T)
        model,_=train_fold(self.x,c,d)
        a=predict(model,self.x,self.risk)
        np.testing.assert_array_equal(a[:,0],a[:,4])
        np.testing.assert_array_equal(a[:,3],a[:,5])

    def test_no_matrix_gap(self):
        means=np.vstack([self.c[self.y==k].mean(0) for k in range(4)])
        model,_=train_fold(self.x,self.c,center(self.c-means[self.y]))
        a=predict(model,self.x,self.risk)
        np.testing.assert_array_equal(a[:,0],a[:,1])
        np.testing.assert_array_equal(a[:,0],a[:,5])
        np.testing.assert_array_equal(a[:,3],a[:,4])


if __name__=='__main__':
    unittest.main()
