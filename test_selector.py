import unittest
import numpy as np
from selector import select


class Tests(unittest.TestCase):
    def test_top_and_duplicate(self):
        # The second frame is a near-copy of the first.
        self.assertEqual(select([[1,0],[1,.01],[.6,.8],[0,1]],[1,0],2).tolist(),[0,2])

    def test_refine(self):
        self.assertEqual(select([[1,0],[1,.01],[.6,.8],[0,1]],[1,0],2,group=1).tolist(),[0,1])

    def test_edges(self):
        for k in [0,1,8,32,150]:
            ids = select(np.ones((128,3)), [1,1,1], k)
            self.assertEqual(len(ids),min(k,128))
            self.assertEqual(len(set(ids)),len(ids))
        with self.assertRaises(ValueError):
            select([[1,2]],[1,1],2,group=0)

    def test_scalar_reference(self):
        rng = np.random.default_rng(7)
        for n in [15,32,128]:
            x = rng.standard_normal((n,24))
            x /= np.linalg.norm(x,axis=1,keepdims=True)
            r = x[:,0]
            d = np.maximum(1-x@x.T,1e-6)
            score = [(r[i]-r.min())*min((d[i,j] for j in range(n) if r[j]>r[i]),
                     default=d.max()) for i in range(n)]
            np.testing.assert_array_equal(select(x,np.eye(24)[0],8),np.argsort(score)[::-1][:8])
