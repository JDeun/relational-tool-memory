import unittest

import numpy as np
import rtm_repair_memofixedmix_policy as p


class PolicyTests(unittest.TestCase):
    def test_weight_and_position(self):
        ep = np.ones((2, 3, 4, 2, 10))
        ep[:, :, :, 0] = -1
        step = np.full((2, 3, 4, 3, 4), 8.0)
        features = np.full((2, 3, 4, 3, 10), 5.0)
        ridge = 2 * ep[..., 0]
        b, c = p.contrasts(ep, step, features, ridge)
        np.testing.assert_array_equal(b[0, 0, 0], [-1] * 13 + [-2, -1])
        np.testing.assert_array_equal(c[0, 1, 0, :, 3], [-1, -1, 1])
        np.testing.assert_array_equal(c[1, 1, 2, :, 1], [-0.5, 0, 0.5])
        np.testing.assert_array_equal(c[1, 1, 2, :, 13], [-1, 0, 1])
        np.testing.assert_array_equal(
            c[1, 0, 2, 2], [8, 0.5, 5, 1, 1, -1, 8, 8, 5, 0.5, 5, 0.5, 0.5, 1, 8]
        )

    def test_paired_sign(self):
        x = np.zeros((2, 3, 4, 2, 10, 2))
        x[:, :, ::2, :, :, 0] = 1
        x[:, :, 1::2, :, :, 1] = 2
        np.testing.assert_array_equal(p.pair(x), 1.5)

    def test_observable_collision(self):
        from unittest.mock import patch

        from rtm_repair_memofixedmix_data import flips

        d = {
            "profiles": np.zeros((3, 2)),
            "testKey": np.zeros((1024, 3, 19)),
            "coef": np.zeros(171),
            "flip": flips(64),
            "runs": np.zeros((64, 3, 3), int),
        }
        d["runs"][:16, 0, 1] = 1
        z = {
            k: np.zeros((2, 3, 1024, c, r, 2))
            for k, c, r in [("endpoint", 2, 10), ("step", 3, 4), ("feature", 3, 10)]
        }
        z["step"][:, :, ::2, :, :, 0] = 1
        with patch.object(p, "validate"):
            b, c = p.policy(d, z, {})
        np.testing.assert_array_equal(b, 0)
        np.testing.assert_array_equal(c[:, 16:], 0)
        self.assertTrue((c[:, :16, 0, :, :, 0, :, 0] > 0.1).all())
        self.assertTrue((c[:, :16, 1, :, :, 1, :, 0] > 0.1).all())
        np.testing.assert_array_equal(c[:, :16, 1, :, :, 0, :, 0], 0)
        np.testing.assert_array_equal(c[:, :16, 0, :, :, 1, :, 0], 0)
