import unittest

import numpy as np
import rtm_repair_memodaydory_paleheron as p


class Prior(unittest.TestCase):
    def test_uninformative(self):
        np.testing.assert_allclose(p.learn(np.zeros((12, 4))), 0.25)
        np.testing.assert_allclose(
            p.learn(np.tile([0, -200, -200, -200], (12, 1))),
            np.array([13, 1, 1, 1]) / 16,
        )

    def test_change(self):
        a = p.one(np.random.default_rng(944), 3)
        self.assertEqual(a["actual"], 3)
        self.assertAlmostEqual(sum(a["prior"]), 1)
        self.assertLessEqual(
            a["arms"]["learned"][1][0], a["arms"]["oracle"][1][0] + 1e-10
        )
