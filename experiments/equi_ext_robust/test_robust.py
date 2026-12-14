import unittest
import numpy as np
import run

class RobustTests(unittest.TestCase):
    def test_features(self):
        for m in (0,1):
            x,y=run.sim.make(0,5,0,m,10); g,f=run.features(x)
            self.assertEqual(f.shape,(10,10,54));self.assertTrue(np.isfinite(f).all());self.assertFalse(np.diag(y).any())
    def test_permutation(self):
        x,_=run.sim.make(0,4,1,0,20);p=np.random.default_rng(8).permutation(20);inv=np.argsort(p)
        _,f=run.features(x);_,fp=run.features(x[:,p]);np.testing.assert_allclose(f,fp[inv][:,inv],atol=1e-9,rtol=0)
    def test_monotone_marginal(self):
        x,_=run.sim.make(0,1,0,1,10);_,f=run.features(x);_,fp=run.features(np.log1p(x)*np.arange(1,11));np.testing.assert_allclose(f,fp,atol=1e-9,rtol=0)
    def test_role_separation(self):
        x,_=run.sim.make(0,0,0,0,10);xp,_=run.sim.make(1,0,0,0,10);self.assertFalse(np.array_equal(x,xp))
    def test_undefined_ap(self):
        self.assertTrue(np.isnan(run.ap(np.zeros(3,dtype=bool),np.arange(3))))
if __name__=='__main__':unittest.main()
