"""Synthetic checks for the lower-reliability conflict decomposition."""

import unittest

import numpy as np
import rtm_doubt_score as s


class DoubtTests(unittest.TestCase):
    def test_agreement_masks_and_silent_savings(self):
        x = {name + "_prior": np.ones(192) * 0.2 for name in ("qwen", "gemma")}
        y = np.zeros((2, 9, 2, 2, 4, 96, 4, 4), dtype=np.int8)
        c = np.zeros((*y.shape[:-1], 3), dtype=np.int8)
        y[:, 3, :, 0] = 2
        c[:, 3, :, 0, ..., 0] = 1
        z = s.groups(x, y, s.s.weights(*s.CASES[0]), c)
        np.testing.assert_allclose(z[:, :, 0], 0.5)
        np.testing.assert_allclose(z[:, 1, 1], 1)
        np.testing.assert_allclose(z[:, 1, 5:], 0.5)
        np.testing.assert_allclose(z[:, 0, 1:], 0)
        x["qwen_prior"][17] = 0
        with self.assertRaises(ValueError):
            s.groups(x, y, s.s.weights(*s.CASES[0]), c)

    def test_low_strength_updates_both_routes(self):
        a = np.zeros((2, 192, 2))
        a[..., 1] = 1
        y = np.zeros((2, 2, 4, 192, 2, 2))
        z = np.zeros(192)
        scale = np.ones(7)
        result = s.plan.old.select(y, a, z, scale, 1, np.zeros((2, 192)), strength=0.5)
        expected = 0.5 + 0.5 * (s.d.policy.Q - 0.5)
        np.testing.assert_allclose(result["sender"][3, 1, :, 0], expected)
        np.testing.assert_allclose(result["sender"][3, 0, :, 0], 1 - expected)
        np.testing.assert_allclose(result["sender"][2], 0.5)


class BoundaryTests(unittest.TestCase):
    def test_root_limits(self):
        import rtm_doubt_boundary as b

        self.assertEqual(b.crossing(-1, 3), 0.25)
        self.assertEqual(b.crossing(3, -1), 0.75)
        for a, c in ((0.1, 0.3), (0.0, 0.0), (1.0, np.nan)):
            with self.assertRaises(ValueError):
                b.crossing(a, c)

    def test_constant_loss(self):
        import rtm_doubt_boundary as b

        y = np.zeros((2, 9, 2, 2, 4, 96, 4, 4), dtype=np.int8)
        y[:, 3] = 2
        np.testing.assert_allclose(b.evaluate(y, 0.13, 0.76), 2.0)
