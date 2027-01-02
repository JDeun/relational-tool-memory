"""Exact support, display orientation and weighted score decomposition."""

import unittest

import numpy as np
import rtm_repair_memogatecoverage as coverage


class GateCoverage(unittest.TestCase):
    def test_signed_numeric_membership(self):
        rows = np.zeros((5, 57))
        rows[1, 19] = 1
        rows[2] = -rows[1]
        rows[3, 19] = np.nextafter(1.0, 2.0)
        rows[4, 38] = 1
        masks = coverage.partitions(rows, {tuple(-rows[0]), tuple(rows[1])})
        np.testing.assert_array_equal(masks["zero"], [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(masks["seen"], [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(masks["nonzero_unseen"], [0, 0, 1, 1, 1])

    def test_paired_keys_keep_both_orders(self):
        key = np.zeros((64, 2, 2, 2, 2, 3, 19))
        key[0, 1, 0, 0, :, 2, 4] = [3, -3]
        rows = coverage.keys({"testKey": key})
        self.assertEqual(rows[4, 42], 3)
        self.assertEqual(np.count_nonzero(rows), 1)
        key[0, 1, 0, 0, 1, 2, 4] = 3
        with self.assertRaises(AssertionError):
            coverage.keys({"testKey": key})

    def test_pinned_panels(self):
        counts, effects = coverage.report()
        for panel, zero, unique, seen in (
            (7945, 298, 114, (512, 114)),
            (7966, 146, 186, (234, 21)),
            (7981, 148, 218, (232, 28)),
        ):
            self.assertEqual(counts[panel]["all"], (512, unique))
            self.assertEqual(counts[panel]["zero"], (zero, 1))
            self.assertEqual(counts[panel]["seen"], seen)
        for run, unseen_mass in ((7979, 0.539828125), (7985, 0.54059375)):
            t = effects[run]
            self.assertAlmostEqual(t["unseen"][0, 0], unseen_mass)
            np.testing.assert_allclose(t["zero"][:, 1:], 0, atol=1e-12)
            for a, b in (("zero", "nonzero"), ("seen", "unseen")):
                np.testing.assert_allclose(t[a] + t[b], t["all"], atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                t["nonzero_seen"] + t["nonzero_unseen"],
                t["nonzero"],
                atol=1e-12,
                rtol=0,
            )
        # Contributions add to the unnormalized contrast, with and without a call.
        np.testing.assert_allclose(
            100 * effects[7985]["unseen"][:, 1:],
            [[-0.570333, -0.669694], [-0.532426, -0.461133]],
            atol=1e-6,
            rtol=0,
        )
