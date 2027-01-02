import unittest

import numpy as np
import rtm_repair_memodaydory_driftrockjay as g


class Sign(unittest.TestCase):
    def test_match(self):
        x = np.arange(256)
        bits = (x[None] >> np.arange(8)[:, None]) % 2
        np.testing.assert_allclose(g.estimate(bits), g.direct(bits), atol=1e-12)
        np.testing.assert_allclose(g.estimate(bits, 0.5), 0.5)

    def test_hidden_flip(self):
        np.testing.assert_array_equal(
            g.history(167356001, 0, 16), g.history(167356001, 4, 16)
        )
        self.assertNotEqual(g.FLIPPED[0], g.FLIPPED[4])

    def test_intervention(self):
        model = g.b.fit(167356002)
        for k in g.a.a.CASES:
            g.trial(167356102 + k, k, g.f.initial(167356003), model, 24)
