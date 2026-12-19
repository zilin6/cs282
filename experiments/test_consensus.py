"""Synthetic tests for the B7 gate and trace-paired random-retention comparison."""
import unittest
from unittest.mock import patch
from itertools import combinations, product

import consensus as cs
import numpy as np


class Tests(unittest.TestCase):
    def test_strict_advantage_not_unanimous_argmin(self):
        a=np.zeros(6,dtype=int)
        b=np.array([1,1,1,1,0,1])
        # A third action leads in every submodel, but b still improves on a.
        scores=np.tile([2.,1.,0.],(6,1))
        sub=np.tile(cs.margins(scores,a,b)[:,None],(1,4))
        sub[0,0]=0.
        sub[2,1]=-1.
        sub[5,3]=0.
        full=np.array([2.,1.,2.,1.,0.,3.])
        fold=np.array([1,1,1,2,2,2])
        acts=cs.gate(a,b,full,sub,fold)
        np.testing.assert_array_equal(acts[:,2],[0,1,0,1,0,0])
        # Tied leaders in fold 1 use row order. Fold 2 keeps its own best margin.
        np.testing.assert_array_equal(acts[:,3],[1,0,0,0,0,1])

    def example(self):
        fold=np.repeat([1,2,3],4)
        gain=np.array([4.,-1.,-.25,0.,2.,-3.,1.,-2.,0.,0.,0.,0.])
        pp=np.column_stack((np.maximum(gain,0),np.maximum(-gain,0)))
        a=np.zeros(len(pp),int)
        b=(gain!=0).astype(int)
        g=np.zeros_like(a)
        g[[0,4,5,6]]=1
        actions=np.column_stack((a,b,g,g))
        return fold,pp,actions,gain

    def test_random_expectation_by_enumeration(self):
        fold,pp,actions,gain=self.example()
        report=cs.random_report(actions,pp,fold)
        self.assertEqual(report[-1]['F_changes'],0)
        self.assertEqual(report[-1]['random_severe'],0.)
        row=report[0]
        options=[]
        for left,right in product(combinations(range(3),1),combinations(range(4,8),3)):
            g=gain[list(left+right)]
            options.append([g.sum()/len(fold),(g<=-1.).sum(),-g[g<=-1.].sum()/len(fold)])
        np.testing.assert_allclose(np.mean(options,axis=0),
            [row['random_gain_pp'],row['random_severe'],row['random_severe_loss_pp']])
        self.assertEqual(row['F_severe'],3)
        self.assertAlmostEqual(row['foregone_saved_pp'],0.)
        self.assertAlmostEqual(row['avoided_lost_pp'],3.25/12)
        self.assertAlmostEqual(row['severe_avoided_vs_random'],row['random_severe']-1)

    def test_paired_resampling_recomputes_rates(self):
        fold,pp,actions,gain=self.example()
        values=cs.contributions(actions,pp)
        rng=np.random.default_rng(282)
        draws=rng.integers(0,6,(137,6))
        expected=[]
        for trace in draws:
            idx=np.column_stack((trace*2,trace*2+1)).ravel()
            f=fold[idx]
            z=gain[idx]
            accepted=actions[idx,2]
            w=np.zeros(len(f))
            for j in (1,2,3):
                changed=(f==j)&(z!=0)
                if changed.any():
                    w[changed]=accepted[changed].mean()
            expected.append([np.mean(z*(accepted-w)),np.sum((z<=-1)*(w-accepted)),
                             np.mean(np.where(z<=-1,-z,0)*(w-accepted))])
        with patch.object(cs,'BOOT',len(draws)):
            actual=cs.bootstrap(values,fold)
        np.testing.assert_allclose(actual,np.quantile(expected,[.025,.975],axis=0),atol=1e-14)

    def test_no_switches(self):
        with patch.object(cs,'BOOT',9):
            rows=cs.random_report(np.zeros((4,4),int),np.ones((4,2)),np.array([1,1,2,2]))
        for key in cs.DIFFS:
            for suffix in ('','_lo','_hi'):
                self.assertEqual(rows[0][key+suffix],0.)


if __name__=='__main__':
    unittest.main()
