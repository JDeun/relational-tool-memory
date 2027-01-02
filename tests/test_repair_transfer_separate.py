"""Sanity checks of the separated teacher-free controls and oracle bounds."""

import unittest

import numpy as np
import rtm_repair_transfer_bound as bound
import rtm_repair_transfer_product as product
import rtm_repair_transfer_separate as separate


class TestSeparate(unittest.TestCase):
    def test_positive_pure_channels(self):
        p = np.array(
            [[-1, 0], [0, 0], [0, 0.9], [0.2, 0.8], [0.6, 0], [0, 0.7], [0.5, 0]]
        )
        np.testing.assert_array_equal(separate.pure_indices(p), [4, 2])
        with self.assertRaises(ValueError):
            separate.pure_indices(p[:4])

    def test_no_test_dependency(self):
        rng = np.random.default_rng(39)
        a = {
            "train": rng.integers(2, size=96),
            "dev_family": np.repeat(np.arange(12), 8),
        }
        u = {"scale": np.ones((2, 6)), "devFeatures": rng.normal(size=(96, 2, 6))}
        test = rng.normal(size=(48, 2, 6))
        ref = separate.ridge(a, u, {"features": test})
        alt = separate.ridge(a, u, {"features": -test})
        np.testing.assert_array_equal(ref[0], alt[0])
        np.testing.assert_array_equal(ref[1], alt[1])
        np.testing.assert_allclose(ref[2] + alt[2], 2 * ref[1][0], atol=1e-12, rtol=0)

    def test_hidden_rule_not_oracle_input(self):
        c = {"kind": np.repeat(np.arange(3), 2), "answers": np.zeros((8, 6), int)}
        z = {"target": np.tile([0, 1], (1, 3))}
        b = {"policy": np.full((5, 1, 8), 1 / 8)}
        w = np.ones((1, 6))
        np.testing.assert_allclose(bound.bounds(c, z, b, w), 0.61375)
        c["answers"][7] = z["target"][0]
        result = bound.bounds(c, z, b, w)
        np.testing.assert_allclose(result[[0, 6]], 0.61375)
        np.testing.assert_allclose(result[[7, 8]], 0.8275)
        np.testing.assert_allclose(result[1:6], 0.61375 + 0.21375 / 8)
        v = {"index": np.array([np.arange(17)[:, None]])}
        reader = np.zeros((1, 1, 1, 17))
        reader[..., 15:] = [1, -1]
        score = product.score_policy(c, z, b, v, w, reader)
        np.testing.assert_allclose(score[0, 0, 0, :, 0], result[:6])
