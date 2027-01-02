import unittest

import numpy as np
import rtm_repair_ruleprobe_score as s


class Scores(unittest.TestCase):
    def test_integral(self):
        rng = np.random.default_rng(7343)
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        idx = rng.permutation(idx)
        raw = rng.integers(-1, 2, (2, 4, 2, 128, 251), dtype=np.int8)
        raw[:, 0, 0, :, 0] = 1 - 2 * idx[:, 2]
        raw[:, 0, 1, :, 0] = -raw[:, 0, 0, :, 0]
        raw[:, 1:, :, :, :1] = 0
        y = s.integrate(idx, {"raw": raw, "passed": np.ones(2, bool)})
        np.testing.assert_array_equal(y["correct"][:, :, 0], [[128, 0], [128, 0]])
        for j, b in enumerate([0.25, 0.5, 0.7, 0.95]):
            np.testing.assert_allclose(y["groups"][:, j, :, 0], 0.8 * b + 0.5 * (1 - b))

    def test_gates(self):
        g = np.full((2, 4, 8, 251), 0.5)
        g[..., 5] = 0.54

        def score():
            return s.summarize(g, np.ones(2, bool))

        self.assertTrue(score()["trust"].all())
        self.assertTrue(score()["internal"].all())
        g[:, 1, :, 5] = 0.489
        self.assertFalse(score()["trust"].any())
        g[:, 0, :, 248] = 0.65
        self.assertFalse(score()["internal"].all())
        g[..., 5] = 0.54
        g[..., 4] = 0.535
        np.testing.assert_array_equal(score()["trust"], [[True, False], [True, False]])
        self.assertFalse(s.summarize(g, np.zeros(2, bool))["trust"].any())
