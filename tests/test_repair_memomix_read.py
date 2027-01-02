import unittest

import numpy as np
import rtm_repair_memomix_read as read


class MarginFusion(unittest.TestCase):
    def test_audit_tie_and_disagreement(self):
        self.assertEqual(read.NAMES, ("mix", "audit", "equal", "replace", "retain"))
        # With 0 and 12 errors, a new negative margin must outweigh 169:1.
        actual = read.decisions(1.0, [-168, -169, -170, -1], 0, [12, 12, 12, 0])
        self.assertEqual(actual.dtype, np.int8)
        np.testing.assert_array_equal(
            actual,
            [
                [1, 1, -1, -1, 1],
                [0, 1, -1, -1, 1],
                [-1, 1, -1, -1, 1],
                [0, 1, 0, -1, 1],
            ],
        )
        np.testing.assert_array_equal(read.decisions(2, -1, 12, 0), [-1, -1, 1, -1, 1])

    def test_tolerance_on_normalized_margin(self):
        tiny = np.array([1e-12, -1e-12, 1.1e-12, -1.1e-12])
        np.testing.assert_array_equal(
            read.decisions(tiny, tiny, 1, 6), np.repeat([[0], [0], [1], [-1]], 5, 1)
        )
        # A numerator above 1e-12 can still mean a tie after normalization.
        np.testing.assert_array_equal(read.decisions(1.5e-12, 0, 5, 5), [0, 1, 0, 0, 1])

    def test_all_counts_and_swaps(self):
        i, k = np.indices((13, 13), dtype=np.uint8)[..., None]
        old = np.array([1.3, -0.32, 0.0])
        fresh = np.array([-2.5, -0.6, 0.6])
        got = read.decisions(old, fresh, i, k)
        a, b = (i + 1) / 14, (k + 1) / 14
        w = a * (1 - b) / (a * (1 - b) + b * (1 - a))
        score = (1 - w) * old + w * fresh
        expected = np.where(abs(score) <= 1e-12, 0, np.sign(score))
        np.testing.assert_array_equal(got[..., 0], expected)
        np.testing.assert_array_equal(got, -read.decisions(-old, -fresh, i, k))
        swapped = read.decisions(fresh, old, k, i)
        np.testing.assert_array_equal(
            got[..., [0, 2, 3, 4]], swapped[..., [0, 2, 4, 3]]
        )

    def test_pool_matches_enumeration_across_block_boundary(self):
        rng = np.random.default_rng(127)
        old, fresh = rng.normal(size=(2, 3, 351))
        mass = rng.random((2, 3, 13, 13)) / 169
        mass[1, 2] = 0
        expected = np.zeros((2, 3, 3, 351, 5))
        for i, k in np.ndindex(13, 13):
            weight = mass[:, :, i, k, None, None, None]
            expected += weight * read.decisions(old, fresh, i, k)
        np.testing.assert_allclose(
            read.pool(old, fresh, mass), expected, atol=1e-13, rtol=0
        )

    def test_scalar_pool_preserves_fractional_mass(self):
        mass = np.zeros((13, 13))
        mass[2, 1] = 0.25
        np.testing.assert_array_equal(
            read.pool(0.1, -0.4, mass), [-0.25, -0.25, -0.25, -0.25, 0.25]
        )

    def test_invalid(self):
        for count in (-1, 13, 1.5, True):
            with self.assertRaises(ValueError):
                read.decisions(1, -1, count, 0)
        with self.assertRaises(ValueError):
            read.decisions(np.inf, 1, 2, 0)
        for mass in (np.zeros(13), -np.ones((13, 13)), np.full((13, 13), np.nan)):
            with self.assertRaises(ValueError):
                read.pool(1, 0, mass)
        with self.assertRaises(ValueError):
            read.pool([1], [1, 2], np.zeros((13, 13)))
