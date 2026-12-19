"""Small numerical tests of the nested decisions. No private inputs required."""
import unittest
import numpy as np
from strength import choose, search, mse_alpha
from direction import gradient, softmin, transform, fit_step
from check_strength import exhaustive


class Tests(unittest.TestCase):
    def test_interior_only(self):
        # The middle line is optimal between 0.3 and 0.7 only.
        s=np.array([[0.,.3,1.]])
        h=np.array([[1.,0.,-1.]])
        loss=np.array([[4.,0.,2.]])
        chosen,bounds=search(s,h,loss,loss)
        self.assertAlmostEqual(chosen['P'],.5)
        self.assertEqual(bounds['personalized_gain'],4.)

    def test_crossing_tie(self):
        # At exactly 1/2 a third action wins only through deterministic tie-breaking.
        s=np.array([[.5,0.,1.]])
        h=np.array([[0.,1.,-1.]])
        c=np.array([[0.,2.,1.]])
        selected,_=search(s,h,c,c)
        self.assertEqual(selected['P'],.5)
        no_gain,_=search(s,h,c*0,c*0)
        self.assertEqual(no_gain['P'],0.)

    def test_flat(self):
        x=np.eye(4)
        selected,bound=search(x,x,x,x)
        self.assertEqual(selected,dict(P=0,F=0))
        self.assertEqual(bound['reachable'],0)
        self.assertEqual(mse_alpha(x,x*0,x),0.)
        self.assertAlmostEqual(mse_alpha(x,-x,.8*x),.2)

    def test_exhaustive_search(self):
        rng=np.random.default_rng(282)
        for _ in range(12):
            s,h,c,r=rng.normal(size=(4,24,7))
            params,bounds=search(s,h,c,r)
            optimum,individual,_,_=exhaustive(s,h,c,r)
            for label,l,expect in zip('FP',(c,r),optimum):
                act=choose(s,h,params[label])
                self.assertAlmostEqual(l[np.arange(len(s)),act].mean(),expect)
            self.assertAlmostEqual(bounds['personalized_gain'],individual)

    def test_gradient(self):
        rng=np.random.default_rng(282)
        z,s,l=[rng.normal(size=size) for size in ((50,8),(50,18),(50,18))]
        tau=.41
        w=rng.normal(size=(8,18))
        def loss(step):
            return (softmin(s+step*z@w,tau)*l).sum(1).mean()
        g=gradient(z,s,l,tau)
        self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,-(w*g).sum(),places=8)
        np.testing.assert_allclose(gradient(z,s,l+l[:,1:2],tau),g,atol=1e-12)
        np.testing.assert_allclose(g.sum(1),0.,atol=1e-12)

    def test_bounded_transform_and_cost_unit(self):
        rng=np.random.default_rng(282)
        z,s,c=[rng.normal(size=size) for size in ((100,7),(100,18),(100,18))]
        val=np.full((2,7),1e12)
        train,pred=transform(z,val)
        self.assertTrue(np.linalg.norm(pred,axis=1).max()<=2.)
        np.testing.assert_allclose(train.mean(0),0,atol=1e-13)
        np.testing.assert_allclose(fit_step('F',z,s,c,3*c,val),fit_step('P',z,s,c,3*c,val),atol=1e-12)


if __name__=='__main__':
    unittest.main()
