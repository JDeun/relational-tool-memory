import unittest

import numpy as np
import rtm_repair_memodaydory_oaktarnlark as d


class Output(unittest.TestCase):
    def test_identity(self):
        rng = np.random.default_rng(266766001)
        st = d.b.start(rng.normal(size=16))
        signs = []
        for _ in range(24):
            signs.append(int(rng.integers(2)))
            st = d.b.advance(st, rng.uniform(0.1, 0.9, size=2), signs)
            p = d.read(st, d.b.mode(st[0]) / st[0].sum(), 0.5, 0.5)
            np.testing.assert_allclose(p["memory"], p["output"], rtol=0, atol=1e-12)

    def test_effect(self):
        st = d.b.start(np.zeros(16))
        p = d.read(st, np.array([1.0, 0.0]), 0.5, 0.5)
        self.assertAlmostEqual(p["output"][0] - p["memory"][0], 0.25)
