import unittest

import numpy as np
import rtm_repair_memodaydory_oakhillwren as c


class TestRecent(unittest.TestCase):
    def test_partial(self):
        _, _, z = c.stream(162556001, 3, 12)
        self.assertEqual(z.shape, (512, 2))

    def test_scenarios(self):
        t = c.b.fit(162556002)
        for k in c.a.CASES:
            data = c.trial(162556100 + k, k, t, 64)
            self.assertTrue(0 <= data["params"] <= 1)

    def test_gate(self):
        D = c.r.laws(c.r.truth(), 8)
        x = np.zeros((512, 2), int)
        p, w = c.update(D, x, x)
        self.assertAlmostEqual(w, 0.5)
        np.testing.assert_allclose(p["old"], p["memory"])
