import unittest

import numpy as np
import rtm_trust_unique_prevalence as study


class Prevalence(unittest.TestCase):
    def test_crossings(self):
        self.assertEqual(
            study.interval([[-1, 3], [3, -1]]),
            {"range": [0.25, 0.75], "strictInterior": True},
        )
        self.assertIsNone(study.interval([[-3, 1], [1, -3]]))
        self.assertEqual(
            study.interval([[0, 0]]), {"range": [0.0, 1.0], "strictInterior": False}
        )
        self.assertEqual(
            study.interval([[1, -1], [-1, 1]]),
            {"range": [0.5, 0.5], "strictInterior": False},
        )
        self.assertIsNone(study.interval([[-1, -2]]))

    def test_grid(self):
        rows = np.tile([[-1.0, 3.0], [3.0, -1.0], [1.0, 1.0]], (8, 1, 1))
        self.assertEqual(study.stable(rows)["ranges"], [[0.251, 0.749]])
        rows[0] = [-100, -100]
        self.assertEqual(study.stable(rows)["atHalf"], 0.25)
        self.assertEqual(study.stable(rows)["ranges"], [])

    def test_link_balance(self):
        y = np.ones((8, 16, 64))
        m = np.tile(np.arange(16) < 8, (8, 1))
        p = {k: y * 0 for k in study.REFS}
        p["candidate"] = m[:, :, None] * y
        ref = {"brier": {k: float(((v - y) ** 2).mean()) for k, v in p.items()}}
        results = study.panel(y, m, p, "candidate", ref)
        for v in results.values():
            self.assertEqual(v["endpoints"], [[0.0, 1.0]] * 3)
            self.assertEqual(v["bootstrap"]["atHalf"], 1.0)
        m[0] = False
        with self.assertRaises(AssertionError):
            study.panel(y, m, p, "candidate", ref)
