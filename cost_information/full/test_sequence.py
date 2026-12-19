"""Check the requested order, integrity gates, and numerical equivalence on synthetic rows."""
from pathlib import Path
from unittest import TestCase,main,mock
from tempfile import TemporaryDirectory
import contextlib,io,json
import sequence as s
import train as t
import residual as r
from test_residual import synthetic, fake_public
import numpy as np
class Tests(TestCase):
    @mock.patch.object(t,'check_artifacts',return_value={'weights':'synthetic'})
    @mock.patch.object(t,'public_predict',side_effect=fake_public)
    def test_order(self,public,release):
        with TemporaryDirectory(dir=t.BASE/'scratch') as tmp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp);dev=root/'dev.csv'; data=root/'data.csv';out=root/'sequence'
            rows=synthetic();t.save(dev,[z for z in rows if z['split']!='test'])
            for n in (1,2):
                with self.assertRaises(ValueError):s.fit(n,dev,out)
            for n,allowed in enumerate([{'linear','correction','matrix'},{'soft_full','soft_full_pp'},{'direct_ridge','class_ridge','direct_ridge_pp'}]):
                s.fit(n,dev,out)
                d=out/s.STEPS[n]
                self.assertTrue((d/'validation.csv').exists())
                with np.load(d/'locked.npz') as pars:
                    self.assertTrue(allowed<=set(pars.files))
                    if n<2:self.assertNotIn('direct_ridge',pars)
                    if n==0:self.assertNotIn('soft_full',pars)
                self.assertFalse(data.exists());public.assert_not_called()
                frozen=t.digest(d/'lock.json')
                s.fit(n,dev,out)
                self.assertEqual(frozen,t.digest(d/'lock.json'))
                if n<2:
                    with self.assertRaises(ValueError):s.score(dev,out,40)
            t.save(data,rows);s.score(data,out,40)
            self.assertEqual(public.call_count,1)
            s.score(data,out,40);self.assertEqual(public.call_count,1)
            # Legacy code is used as a test oracle on synthetic numbers only.
            f=root/'ref';h=root/'ref_res'
            t.fit_stage(dev,f,False,False,1);r.fit(dev,h,f)
            ordered={}
            for name in s.STEPS:
                with np.load(out/name/'locked.npz') as p:ordered.update(dict(p))
            for folder in (f,h):
                with np.load(folder/'locked.npz') as p:
                    for key in p:np.testing.assert_allclose(ordered[key],p[key],rtol=1e-12,atol=1e-12)
            q=out/'holdout'
            self.assertEqual(len(s.read(q/'choices.csv')),6)
            self.assertTrue((q/'residual_and_ridge'/'contrasts.csv').exists())
            self.assertTrue((q/'softmax'/'contrasts.csv').exists())
            (out/s.STEPS[0]/'locked.npz').write_bytes(b'changed')
            with self.assertRaises(ValueError):s.score(data,out,40)
if __name__=='__main__':main(verbosity=2)
