import unittest

import numpy as np
import rtm_repair_memodaydory_peakgull as t


class Residual(unittest.TestCase):
    def test_empty(self):
        rng = np.random.default_rng(9090741)
        fields, _ = t.s.scene(rng, t.s.TEST[0])
        n, tar, scan, act, b, y = fields
        no = (n, tar, scan * 0, act, b, np.full_like(y, b[0]))
        self.assertTrue(np.allclose(t.blank(fields), t.s.analyze(no)[1]["mix"]))

    def test_local(self):
        t.torch.set_num_threads(1)
        rng = np.random.default_rng(9090742)
        system, _ = t.fit(9090743, rng, 8, 1)
        data = [t.sample(rng, e, True) for e in t.s.TEST]
        metrics = t.evaluate(system, data)
        self.assertIn("middle_off", metrics)
        self.assertTrue(all(np.isfinite(v).all() for v in metrics.values()))
