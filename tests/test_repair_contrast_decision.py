import unittest

import numpy as np
import rtm_repair_contrast_decision as decision
import rtm_repair_contrast_score as grade


class Decision(unittest.TestCase):
    def setUp(self):
        self.path = np.full((2, 10, 48, 2, 2, 16), 0.65)
        self.path[:, 0] += 0.005
        self.mass = np.full((2, 5, 48), 0.56)
        self.hit = np.full((2, 10, 48), 0.5)
        self.pairs = np.arange(48).reshape(6, 2, 2, 2)

    def compare(self):
        return decision.compare(self.path, self.mass, self.hit, self.pairs)

    def test_guard(self):
        self.assertTrue(self.compare()["screen"])
        self.mass[0] = 0.5
        self.path[1, 0, self.pairs[:, 0]] = 0.63
        self.path[1, 0, self.pairs[:, 1]] = 0.70
        r = self.compare()
        self.assertFalse(r["modelPass"].any())
        np.testing.assert_allclose(r["guard"][1], [-0.02, 0.05])

    def test_reselection(self):
        shift = np.where(np.arange(48) % 4 < 2, 0.05, -0.05)
        self.path[:, 1] += shift[:, None, None, None]
        self.path[:, 2] -= shift[:, None, None, None]
        out = self.compare()
        self.assertTrue((out["advantage"] > 0).all())
        self.assertTrue((out["advantageInterval"][0] < 0).all())
        self.assertFalse(out["screen"])

    def test_ties(self):
        p = {
            "probability": self.hit,
            "choice": np.zeros_like(self.path, dtype=np.int8),
            "weight": np.full((2, 4, 48, 4), 0.25),
            "outputWeight": np.full((2, 48, 4), 0.25),
        }
        v = grade.metrics(
            p,
            self.pairs,
            np.ones((48, 2, 16)),
            np.tile(np.arange(4), (48, 1)),
            np.arange(48) % 2,
        )
        np.testing.assert_allclose(v["mass"], 0.5)
        np.testing.assert_allclose(v["path"], 0.61375)
        np.testing.assert_allclose(v["hit"], 0.5)
