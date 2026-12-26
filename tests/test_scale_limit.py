import unittest

import numpy as np
import rtm_carry_online_budget_scale_limit as study


class LimitTest(unittest.TestCase):
    def test_sweep_against_grid(self):
        rng = np.random.default_rng(109)
        p = rng.random(31)
        p[:4] = [0, 0, 1, 1]
        y = rng.integers(0, 2, len(p))
        d = rng.normal(size=len(p))
        d[:6] = [1, -1, -1, 1, 0, 0]
        w = rng.random(len(p))
        w[7:10] = 0
        for direction in (d, -d):
            best, t = study.maximum(p, direction, y, w)
            grid = np.linspace(0, 4, 4001)[:, None]
            scores = (
                ((p - y) ** 2 - (np.clip(p + grid * direction, 0, 1) - y) ** 2) * w
            ).sum(1)
            self.assertGreaterEqual(best, scores.max() - 1e-13)
            self.assertAlmostEqual(
                best, w @ ((p - y) ** 2 - (np.clip(p + t * direction, 0, 1) - y) ** 2)
            )
        keys = np.arange(len(p)) % 4
        gain, t = study.tables(keys, 12, p, d, y, w)
        self.assertGreaterEqual(gain[1], gain[0])
        self.assertFalse(t[:, 4:].any())

    def test_empty_motion(self):
        p = np.array([0.0, 0.5, 1.0])
        self.assertEqual(study.maximum(p, p * 0, p, p), (0.0, 0.0))
        self.assertEqual(study.maximum(p, np.array([-1.0, 0, 1.0]), p, p), (0.0, 0.0))
