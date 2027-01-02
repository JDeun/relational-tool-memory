import unittest

import numpy as np
import rtm_repair_memodaydory_redwingowl as r


class Anytime(unittest.TestCase):
    def test_ratio(self):
        for i in range(8):
            np.testing.assert_allclose(
                (r.VALUES[:, i, None] * (r.VALUES / r.VALUES[:, i, None])).sum(0), 1
            )

    def test_repeated(self):
        x = np.full((1, 12), 6)
        value, n = r.stop(x, r.VALUES)
        self.assertEqual(value[0], 6)
        self.assertEqual(n[0], 4)

    def test_noise(self):
        self.assertAlmostEqual(r.VALUES[[1, 3, 5, 7], 0].sum(), r.E)
