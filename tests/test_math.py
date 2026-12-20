import itertools, unittest, json
from pathlib import Path
import numpy as np
from src.otsu.core import exact, direct, score, prefix
from src.optimizers.tpe import run, density
from src.metrics.cost import flops

class TestMath(unittest.TestCase):
    def test_exact(self):
        for h in [np.array([1,4,0,2,1,13,3,5,6]),np.arange(1,11)]:
            t,v=exact(np,h)
            values=[score(np,prefix(np,h),np.array(a)) for a in itertools.combinations(range(len(h)-1),5)]
            self.assertAlmostEqual(v,max(values))
            self.assertAlmostEqual(direct(np,h,t),v)

    def test_manual(self):
        h=np.arange(1,257)
        cfg=json.loads(Path("configs/smoke.json").read_text())
        t,v,a,b=run(np,h,cfg,42,30)
        self.assertAlmostEqual(direct(np,h,t),v)
        self.assertAlmostEqual(max(b),v)
        self.assertLessEqual(v,exact(np,h)[1]+1e-7)
        np.testing.assert_array_equal(a,run(np,h,cfg,42,30)[2])
        np.testing.assert_allclose(density(np,np.eye(255),a).sum(axis=1),1)
        self.assertEqual(score(np,prefix(np,h),np.ones(5,dtype=int)),-1)
        self.assertEqual(flops("TPE",21)["objective"],630)
        self.assertEqual(flops("DP")["search"],330245)

if __name__=="__main__":
    unittest.main()
