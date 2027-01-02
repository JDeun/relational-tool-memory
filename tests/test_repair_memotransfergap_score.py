import unittest

import numpy as np
import rtm_repair_memotransfergap_score as g


class Paired(unittest.TestCase):
    def test_dependence_and_advantage(self):
        old = np.full((2, 16, 5, 17, 7), 0.6)
        old[..., 16, :] = 0.4
        old[..., 8, :] = 0.65
        old[..., 13, :] = 0.55
        new = np.repeat(old[:, :, :, None, :, :], 4, 3)
        y = g.evaluate(
            {"groups": old}, {"groups": new}, {"pairs": g.p.pairs(g.p.panel.METHODS)}
        )
        np.testing.assert_allclose(
            y["summary"][0, 2, 3], [0.2, 0.1, -0.05, -0.15, 0.1], atol=1e-12
        )
        np.testing.assert_allclose(y["omit"], 0.1)
        np.testing.assert_allclose(y["adjusted"][:, :, 3], 32 / 32768)
        new[0, 1, 0, 0, 1, 1] = 0.8
        with self.assertRaises(AssertionError):
            g.evaluate(
                {"groups": old},
                {"groups": new},
                {"pairs": g.p.pairs(g.p.panel.METHODS)},
            )
