import unittest

import numpy as np
import rtm_repair_readback_policy as src


class Readback(unittest.TestCase):
    def test_known_labels_reproduce_conditional_answers(self):
        s = np.arange(48) % 2
        d = src.layer.rows(48)[:, 0]
        u, v, r = src.targets(s).T
        means = np.array([[0.8, -5 / 6], [0.59, 0.10]])
        expected = src.layer.labels(s, means)
        np.testing.assert_allclose(
            src.combine(d, u, v, 2 * r, means), expected, atol=1e-15
        )

    def test_no_cue(self):
        vals = np.ones(4)
        z = np.zeros(4)
        means = np.array([[0.0, 0.0], [1.0, 1.0]])
        np.testing.assert_array_equal(src.combine(vals, vals, z, z, means), 0.5 * vals)
        with self.assertRaises(ValueError):
            src.combine(vals, 2 * vals, z, z, means)

    def test_invalid_training(self):
        with self.assertRaises(ValueError):
            src.fit(np.ones((768, 3)), np.arange(48) % 2)
        with self.assertRaises(ValueError):
            src.fit(np.ones((1024, 3)), np.arange(64) % 2)
        with self.assertRaises(ValueError):
            src.targets(np.array([-1, 2]))

    def test_recover_orthogonal_training_bits(self):
        side = np.arange(48) % 2
        x = src.targets(side)
        center, scale, w = src.fit(x, side)
        np.testing.assert_array_equal(np.sign((x - center) / scale @ w), x)
