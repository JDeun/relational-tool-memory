import unittest

import numpy as np
import rtm_repair_sourceaudit_score as s


class Simulated(unittest.TestCase):
    def setUp(self):
        d = s.io.load(s.src.prev.DEST, s.PINS[7096])
        obs = s.src.observe(d)
        obs["action"], _ = s.src.actions()
        self.obs = obs
        self.index = d["index"]
        self.choice = np.zeros((2, 6, 11, 128), dtype=float)

    def test_votes(self):
        rate, use = s.evaluate(self.obs, self.choice, self.index)
        np.testing.assert_allclose(rate[:, :, :, :6], 0.5)
        np.testing.assert_allclose(rate[:, :, 0, 6], 0.5625)
        np.testing.assert_allclose(rate[:, :, 4, 6], 0.5)
        np.testing.assert_allclose(use[..., :3].sum(-1), 1)
        np.testing.assert_allclose(use[..., 2:].sum(-1), 1)
        for e, row in enumerate(s.src.NOISE):
            np.testing.assert_allclose(use[:, :, e, 1, -1], row)
            np.testing.assert_allclose(use[:, :, e, 1, -2], 1 - row)

    def test_reversal(self):
        self.choice[:, 0, 2] = 1 - 2 * self.index[:, 2]
        self.choice[:, 2:4, 2] = -self.choice[:, 0:1, 2]
        rate, _ = s.evaluate(self.obs, self.choice, self.index)
        np.testing.assert_allclose(rate[0, :, 2, 3, :, 2].mean((-2, -1)), s.src.QUALITY)
        np.testing.assert_allclose(
            rate[1, :, 2, 3, :, 2].mean((-2, -1)), 1 - s.src.QUALITY
        )
        np.testing.assert_allclose(rate[:, :, 2, 1, :, 2], 0.8)
        np.testing.assert_allclose(rate[:, :, :, 4, :, 2], 0.5)
        out = s.compare(rate, self.index, np.ones(2, bool))
        self.assertEqual(out["leave"].shape, (8, 2, 4))

    def test_malformed(self):
        with self.assertRaises(ValueError):
            s.evaluate(self.obs, self.choice[:, :5], self.index)
