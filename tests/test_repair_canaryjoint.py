import unittest

import numpy as np
import rtm_repair_canaryjoint_score as score
import rtm_repair_canaryjoint_verify as verify
import rtm_repair_echo_law as law


class Joint(unittest.TestCase):
    def test_three_methods_and_symmetric_ties(self):
        count = law.latent()
        mass, first, mu = law.channels(
            count,
            np.array([[[1] * 4, [-1] * 4], [[-1] * 4, [0] * 4], [[-1] * 4, [0] * 4]]),
        )
        model = {"mass": mass, "first": first, "mu": mu}
        rng = np.random.default_rng(6941)
        x = rng.integers(-1, 2, (2, 3, 2, 2, 2, 64, 2))
        x[:, 2] = 0
        side = rng.integers(2, size=64)
        values = score.grade(model, x, side)
        self.assertTrue((values[:, 2] == 0.5).all())
        result = verify.verify(count, x, side, values)
        self.assertEqual(result["checked"], 6144)
        values[0, 0, 1, 1, 1, 7, 0] += 1e-5
        with self.assertRaises(ValueError):
            verify.verify(count, x, side, values)

    def test_matching_and_cross_method_controls(self):
        pair = np.stack([np.arange(64) % 8, (np.arange(64) + 1) % 8], axis=-1)
        x = np.full((2, 3, 2, 2, 2, 64, 2), 0.6)
        y = np.full((2, 13, 2, 2, 2, 64, 2), 0.6)
        x[:, 0] = 0.63
        y[:, 12] = 1.0
        self.assertTrue(score.screen(x, y, pair)["unique"].all())
        y[0, 7] = 0.626
        x[1, 1] = 0.635
        self.assertFalse(score.screen(x, y, pair)["unique"].any())
