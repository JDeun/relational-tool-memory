"""Synthetic matched-pair checks, without reading experiment captures."""

import unittest

import numpy as np
from rtm_polar_audit import check


class PolarTests(unittest.TestCase):
    def setUp(self):
        self.x = np.ones((2, 2, 3, 48), dtype=float)

    def test_discordant_counts_and_inclusive_tail(self):
        self.x[0, 1, 1, :3] = -1
        self.x[0, 0, 1, 3] = -1
        self.x[0, :, 1, 4] = -1
        self.x[0, :, 2, 4] = -1
        self.x[0, 1, 2, 0] = -1
        r = check(self.x)
        np.testing.assert_array_equal(r["eventHits"][0], [[48, 46, 47], [48, 44, 46]])
        np.testing.assert_array_equal(r["bothMiss"], [[1, 2], [0, 0]])
        np.testing.assert_array_equal(r["discordant"][0, 1], [3, 1])
        self.assertEqual(r["p"][0, 1], 5 / 16)
        reverse = check(self.x[:, ::-1])
        np.testing.assert_array_equal(reverse["discordant"], r["discordant"][..., ::-1])
        self.assertEqual(reverse["p"][0, 1], 15 / 16)
        self.assertEqual(r["p"][1, 0], 1)

    def test_ties_in_either_style_excluded(self):
        self.x[:, 0, :, :12] = 0
        self.x[:, 1, :, 12:24] = -0.0
        self.x[:, 1, :, :12] = -1
        r = check(self.x)
        np.testing.assert_array_equal(r["ties"], np.full((2, 2, 3), 12))
        np.testing.assert_array_equal(r["discordant"], np.zeros((2, 3, 2)))
        np.testing.assert_array_equal(r["p"], np.ones((2, 3)))
        np.testing.assert_array_equal(r["confirmed"], [False, False])

    def test_both_registered_requirements_for_joint(self):
        self.x[0, 1, 0, :12] = -1
        self.x[1, 1, 0, :11] = -1
        self.x[:, 1, 1:] = -1
        r = check(self.x)
        np.testing.assert_array_equal(r["confirmed"], [True, False])
        self.assertEqual(r["p"][0, 0], 1 / 4096)
        self.assertEqual(r["p"][0, 1], 2**-48)
        # A drop of twelve hits also occurs with 30 wins against 18 losses.
        self.x[0, 1, 0, :30] = -1
        self.x[0, 0, 0, 30:] = -1
        r = check(self.x)
        self.assertGreater(r["p"][0, 0], 0.025)
        self.assertFalse(r["confirmed"][0])

    def test_invalid(self):
        for bad in (
            self.x[0],
            self.x[..., :47],
            self.x.astype(int),
            self.x * np.nan,
            self.x * np.inf,
        ):
            with self.assertRaises(ValueError):
                check(bad)
