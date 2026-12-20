"""Synthetic checks of the suspended-memory decision criteria."""

import unittest

import numpy as np
from rtm_trace_suspend_gates import verify


class TestTraceSuspendGates(unittest.TestCase):
    def setUp(self):
        self.price = np.full((2, 16, 5, 256), 0.01)
        self.price[:, 0] = 0
        self.rates = np.zeros((2, 16, 5, 4))
        self.share = np.zeros((2, 16, 5, 256, 24), dtype=bool)
        self.share[:, 0, 4, :, -2:] = True

    def gates(self):
        return verify(self.price, self.rates, self.share)

    def test_all_pass_and_exact_price_threshold(self):
        self.price[:, 1:] = 0.005
        result = self.gates()
        self.assertEqual(set(result), {"relation", "unique", "recovery", "dormant"})
        for flag in result.values():
            self.assertEqual(flag.dtype, np.bool_)
            np.testing.assert_array_equal(flag, [True, True])
        self.price[0, 2, 0] -= 1e-13
        self.price[1, 5, 4] -= 1e-13
        result = self.gates()
        np.testing.assert_array_equal(result["unique"], [False, True])
        np.testing.assert_array_equal(result["dormant"], [True, False])
        self.assertTrue(result["relation"].all())

    def test_paired_stream_variation(self):
        noise = np.arange(256) % 2 * 0.5
        self.price[:] += noise
        self.assertTrue(self.gates()["unique"].all())
        # Permuting only the control retains the mean but defeats paired precision.
        self.price[0, 14, 0] = 0.01 + noise[::-1]
        self.price[1, 5, 4] = 0.01 + noise[::-1]
        result = self.gates()
        np.testing.assert_array_equal(result["relation"], [False, True])
        np.testing.assert_array_equal(result["unique"], [False, True])
        np.testing.assert_array_equal(result["dormant"], [True, False])

    def test_two_standard_errors_requires_strict_excess(self):
        self.price += 0.5
        # The ten deviations sum to zero and their squares sum to 255 / 256.
        # Hence the paired SE is 1 / 256, exactly representable in binary.
        deviations = np.array([16, 12, 10, 3, 1]) / 32
        for arm, world in ((15, 0), (5, 4)):
            cost = self.price[:, arm, world]
            cost[:] = 0.5 + 1 / 128
            cost[:, :5] += deviations
            cost[:, 5:10] -= deviations
            cost[1] += 1e-13
        result = self.gates()
        for key in ("unique", "relation", "dormant"):
            np.testing.assert_array_equal(result[key], [False, True])

    def test_share_threshold_and_prefix(self):
        # The return differences bracket 20 percent of 256 * 8 decisions.
        self.share[:, 0, 4, :, -2] = False
        self.share[0, 0, 4, :153, -2] = True
        self.share[1, 0, 4, :154, -2] = True
        np.testing.assert_array_equal(self.gates()["recovery"], [False, True])
        self.share[1, 15, 4, 42, 17] = True
        self.gates()
        for index in (0, 15, 16):
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.share[1, 15, 4, 42, :17] = False
                self.share[1, 15, 4, 42, index] = True
                self.gates()

    def test_injury_and_silent_tolerances(self):
        self.price += 0.25
        self.price[:, 6, 0] = 0.245 - 5e-13
        self.price[:, 5, 1] = 0.245 - 5e-13
        self.price[:, 13, 2] = 0.245 - 5e-13
        self.rates[:, 0, :, 2] = 5e-13
        result = self.gates()
        for key in ("recovery", "relation", "dormant"):
            self.assertTrue(result[key].all())
        self.price[0, 6, 0] -= 1e-12
        self.price[0, 5, 1] -= 1e-12
        self.price[0, 13, 2] -= 1e-12
        for key in ("recovery", "relation", "dormant"):
            np.testing.assert_array_equal(self.gates()[key], [False, True])
        self.rates[1, 0, 4, 2] += 1e-12
        for flag in self.gates().values():
            self.assertFalse(flag.any())

    def test_each_control_and_silent_comparison(self):
        for arm in range(1, 16):
            with self.subTest(arm=arm):
                self.rates[:, :, 3, 2] = 0.001
                self.rates[1, arm, 3, 2] = 0
                result = self.gates()
                np.testing.assert_array_equal(result["unique"], [True, False])
                self.assertEqual(result["relation"][1], arm < 13)
                self.assertEqual(result["recovery"][1], arm != 6)
                self.assertEqual(result["dormant"][1], arm != 5)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            verify(self.price, self.rates, self.share.astype(int))
        with self.assertRaises(ValueError):
            verify(self.price[..., :-1], self.rates, self.share)
        self.rates[0, 1, 3, 2] = np.nan
        with self.assertRaises(ValueError):
            self.gates()
