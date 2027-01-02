import unittest

import numpy as np
import rtm_repair_forwardguard_score as s


class Bounds(unittest.TestCase):
    def test_no_knowledge(self):
        index = np.array(list(np.ndindex(8, 2, 8)))
        f = {
            **s.p.plans(0.03),
            "votes": np.zeros((2, 128, 4, 2, 7)),
            "passed": np.ones(2, bool),
        }
        z = s.evaluate(index, np.array([[1], [-1]]) * np.ones(128), f)
        np.testing.assert_allclose(z["groups"], 0.5)
        self.assertLessEqual(float(z["solo"]), z["bound"].mean() + s.EPS)
        self.assertTrue(np.all(z["bound"] <= z["known"] + s.EPS))

    def test_exclusion(self):
        g = np.full((2, 12, 8, 8), 0.5)
        g[..., 5] = 0.54
        g[0, 2, :, 3] = 0.57
        a = s.gates(g, np.array([True, False]))
        self.assertTrue(a["trust"][0, 0])
        self.assertFalse(a["trust"][0, 1])
        self.assertFalse(a["internal"][1].any())
