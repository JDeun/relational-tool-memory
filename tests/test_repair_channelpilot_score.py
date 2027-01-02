import unittest

import numpy as np
import rtm_repair_channelpilot_score as score


class ReportingRisk(unittest.TestCase):
    def test_pilot_amortization(self):
        p = score.src.policies()
        p["grid"] = np.unique(p["h"])
        metrics = score.conditional(p)
        metrics["rate"] = metrics["pathRate"][:, :, None]
        mixed = score.mixture(p, metrics)
        self.assertTrue((metrics["calls"] <= 8 + 1e-12).all())
        avg = mixed["mixRisk"].mean(0)
        self.assertAlmostEqual(avg[1] - avg[0], 0.005 * 32 / 128)
        self.assertAlmostEqual(avg[5], 0.25)
        w = mixed["breakEven"]
        self.assertAlmostEqual(avg[0], (1 - w) * avg[2] + w * avg[3])
        np.testing.assert_allclose(mixed["mixCalls"][:, 5], 0)
        np.testing.assert_allclose(mixed["mixRate"][:, :, 0], mixed["mixPathRate"])

    def test_check_values(self):
        p = score.src.policies()
        p["grid"] = np.unique(p["h"])
        p["value"][0] += 0.1
        with self.assertRaises(AssertionError):
            score.conditional(p)

    def test_equal_world_comparison(self):
        rate = np.zeros((2, 6, 2, 21, 64))
        pairs = np.arange(128).reshape(64, 2) % 8
        rate[0, 2, :, 7] = 0.05
        rate[1, 2, :, 9] = 0.01
        rate[0, 2, 1, 20] = 0.049
        out = score.compare(rate, pairs, np.ones(2, bool))
        np.testing.assert_allclose(out["gain"], 0.025)
        np.testing.assert_allclose(out["blankGap"], 0.02)
        np.testing.assert_allclose(out["gap"], [0.02, 0.0005])
        np.testing.assert_array_equal(out["unique"], [True, False])
