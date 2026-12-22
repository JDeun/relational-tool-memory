import unittest

import numpy as np
import rtm_repair_memoreviseprobe_score as s


class Tests(unittest.TestCase):
    def test_budget(self):
        v = np.zeros((2, 64, 2, 2, 2, 15))
        for t in range(2):
            v[:, :, :, t, :, 0] = 1 - 2 * t
            v[:, :, :, :, t, 1] = 1 - 2 * t
        runs = np.zeros((64, 3, 3))
        runs[:, :2, 1] = 1
        x = {"older": s.p.select(np.ones((64, 2, 2, 2, 2))), "rates": s.p.RATES}
        y = s.evaluate({"runs": runs}, {"vote": v}, x)
        g = y["groups"][1, 0]
        np.testing.assert_allclose(g[:, :2, 3], 1 - s.p.RATES / 2)
        np.testing.assert_allclose(g[:, :2, 7], 1 - s.p.RATES)
        np.testing.assert_allclose(y["changed"][0, :, 3], s.p.RATES.mean(1))

    def test_missing(self):
        with self.assertRaises(ValueError):
            s.evaluate({}, {"vote": np.zeros(2)}, {})
