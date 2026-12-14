import unittest,numpy as np
from adaptive import features,generate
class Checks(unittest.TestCase):
    def test_missing_and_constant(self):
        x=np.random.default_rng(7).normal(size=(50,5));x[:,0]=np.nan;x[:,1]=1;x[:25,2]=np.nan
        a=features(x);self.assertTrue(all(np.isfinite(z).all() for z in [a[0],*a[2:]]));self.assertTrue(np.isnan(a[1][0,2]));self.assertAlmostEqual(a[0][0,2],.5)
    def test_permutation(self):
        x,y=generate(0,2,1);p=np.random.default_rng(2).permutation(len(y));inv=np.argsort(p)
        for a,b in zip(features(x),features(x[:,p])):np.testing.assert_allclose(a,b[inv][:,inv],atol=1e-10,equal_nan=True)
    def test_roles(self):
        x,y=generate(0,0,1);z,t=generate(1,0,0);self.assertFalse(np.array_equal(x,z));self.assertEqual(y.sum(),len(y)-1);self.assertEqual(t.sum(),len(t)-1)
if __name__=='__main__':unittest.main()
