import unittest

import numpy as np
import rtm_repair_memodaydory_dawnshorewren as x


class Stay(unittest.TestCase):
    def test_hazard(self):
        stay = 1.0
        for n in range(1, 24):
            leave = x.hazard(n) * stay
            self.assertAlmostEqual(leave, 1 / 46)
            stay -= leave
        self.assertAlmostEqual(stay, 0.5)
        self.assertEqual(x.hazard(24), 0.0)

    def test_event(self):
        seed = 268966001
        params = x.h.fit(seed)
        for k, change in [(1, False), (6, True)]:
            r = x.trial(seed, k, params, "return", change)
            self.assertEqual(r["scores"]["direct"], r["scores"]["memory"])
            self.assertEqual(r["pre"]["n"] + r["post"]["n"], 24)
            for key, v in r["scores"].items():
                np.testing.assert_equal(
                    np.add(r["pre"]["scores"][key], r["post"]["scores"][key]), v
                )
