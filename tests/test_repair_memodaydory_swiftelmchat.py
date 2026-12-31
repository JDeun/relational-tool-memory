import unittest

import numpy as np
import rtm_repair_memodaydory_swiftelmchat as m


class Randomized(unittest.TestCase):
    def test_assignment(self):
        s = 274166001
        draws = [m.a.stream(s, 100, k).integers(3, size=24) for k in range(8)]
        self.assertEqual(set(np.concatenate(draws)), {0, 1, 2})
        self.assertTrue(
            np.array_equal(draws[0], m.a.stream(s, 100, 0).integers(3, size=24))
        )

    def test_transfer(self):
        s = 274166001
        weights, _ = m.f.develop(s + 30000, 1)
        models, counts = m.calibration(s + 40000, weights, 1)
        self.assertEqual(counts[1, 1], 0)
        report = m.trial(s, 7, "return", True, m.j.h.fit(s), weights, models)
        sc = report["scores"]
        self.assertEqual(sc["direct"], sc["memory"])
        self.assertEqual(sc["old_fixed"][3], sc["analytic"][3])
