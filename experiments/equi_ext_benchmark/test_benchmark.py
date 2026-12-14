import unittest
import numpy as np,networkx as nx
from arborescence import variable_root
class SolverTests(unittest.TestCase):
    def test_objective_against_networkx(self):
        rng=np.random.default_rng(741)
        for d in [2,3,5,10,15,25]:
            for j in range(10):
                s=rng.normal(size=(d,d)) if j<8 else rng.integers(-2,3,size=(d,d)).astype(float)
                g=nx.DiGraph();g.add_weighted_edges_from((i,k,float(s[i,k])) for i in range(d) for k in range(d) if i!=k)
                t=nx.maximum_spanning_arborescence(g);a=variable_root(s);b=nx.from_numpy_array(a,create_using=nx.DiGraph)
                self.assertTrue(nx.is_arborescence(b));self.assertTrue(np.isclose(s[a].sum(),sum(s[i,k] for i,k in t.edges)))
    def test_known_tree(self):
        s=np.zeros((3,3));s[0,1]=3;s[1,2]=2
        a=variable_root(s);self.assertTrue(a[0,1] and a[1,2] and a.sum()==2)
if __name__=='__main__':unittest.main()
