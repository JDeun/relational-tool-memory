import unittest

import numpy as np
import rtm_repair_memodaydory_opalibis as r


class Cohort(unittest.TestCase):
    def test_split(self):
        g = np.random.default_rng(73)
        self.assertEqual(len(set(r.modes(g, 28, 0))), 1)
        self.assertEqual(
            np.unique(r.modes(g, 28, 1), return_counts=True)[1].tolist(), [8, 8]
        )

    def test_self(self):
        p = np.ones(4) / 4
        one = np.array([[0.1, 0.5, 2.0, 1.0]])
        np.testing.assert_allclose(r.a.shared(p, one)[0], p)
