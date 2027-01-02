import unittest

import numpy as np
import rtm_repair_memodaydory_sedgebrooklark as c


class TestBank(unittest.TestCase):
    def test_weight(self):
        a, b = [c.t.weights(6, np.array([True, False]), 0.5, m) for m in c.MODELS]
        np.testing.assert_allclose(a, b, atol=1.0e-14)

    def test_expand(self):
        r = c.ratio(np.random.default_rng(164556001).integers(1, 6, (16, 256)))
        np.testing.assert_allclose(c.bank(r), c.expand(r), atol=2.0e-12)
        np.testing.assert_allclose(c.bank(r, (0.5,)), 0.5)

    def test_all(self):
        model = c.b.fit(164556002)
        tab = c.t.tables(model, (8,))[8]
        for k in c.a.CASES:
            self.assertLess(
                c.trial(164556100 + k, k, model, tab, 128)["error"], 2.0e-12
            )
