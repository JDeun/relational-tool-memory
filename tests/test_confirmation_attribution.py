import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_attribution as a


class Attribution(unittest.TestCase):
    def test_groups(self):
        f, b, z = np.indices((2, 2, 2))
        np.testing.assert_array_equal(a.classify(b, z, f).ravel(), np.arange(8))
        with self.assertRaises(ValueError):
            a.classify(f, b, z + 1)

    def test_cancellation_and_delta(self):
        pred = np.zeros((12, 1, 2))
        pred[-3] = 0.9
        pred[-2] = 0.5
        pred[-1] = 0.1
        rates = np.array([[[0.0, 0.5, 0.5], [0.5, 0.0, 0.5]]])
        pred[0] = [0.5, 0.7]
        out = a.contributions(pred, rates, np.array([1.0, 1.0]))
        np.testing.assert_allclose(
            out[0, :, 6:9], [[-0.2, 0.2, 0], [0, 0.16, 0.16]], atol=1e-12
        )
        self.assertEqual(out.shape[-1], len(a.METRICS))
        pred[0] = 0.3
        with self.assertRaises(AssertionError):
            a.contributions(pred, rates, np.array([1.0, 1.0]))

    def test_no_support(self):
        t = np.zeros((2, 4, len(a.METRICS)))
        t[:, 0, 0] = 0.1
        t[1, 1, 0] = 0.2
        t[1, 1, 3] = 0.1
        d = a.summaries(t)
        self.assertIsNone(d["contrasts"]["fromFirst"])
        self.assertIsNone(d["conditional"][2])
        self.assertEqual(d["contrasts"]["mixtureRate"], 0.5)
