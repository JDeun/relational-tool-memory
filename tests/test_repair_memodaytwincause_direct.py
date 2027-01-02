"""Compare the direct control to an independent enumeration of all three groups."""

import unittest
from itertools import product
from math import prod

import numpy as np
from rtm_repair_memodaytwincause_direct import tables


def enumerate_worlds(high, low):
    """Use integer probabilities in twentieths, including 2/20 for each noise bit."""
    count = np.zeros((2, 2, 2, 2, 2), dtype=np.int64)
    faults = np.zeros((*count.shape, 3), dtype=np.int64)
    for policy, monitor in ((high, low), (low, high)):
        rates = (policy,) * 3 + (monitor,) * 3 + (2, 2)
        for bits in product((0, 1), repeat=8):
            weight = prod(
                p if bit else 20 - p for bit, p in zip(bits, rates, strict=True)
            )
            a, b, c, u, v, w, noise0, noise1 = bits
            key = a ^ u, b ^ v, u ^ noise0, v ^ noise1, c ^ w
            count[key] += weight
            faults[key] += weight * np.array([u, v, w])
    checks = count.sum(axis=-1)
    evidence = checks / checks.sum(axis=(2, 3), keepdims=True)
    checked = faults[..., :2].sum(axis=-2) / checks[..., None]
    fresh = faults[..., 2] / count
    return evidence, np.concatenate([checked, fresh], axis=-1)


class TwinCauseDirectTest(unittest.TestCase):
    def test_exhaustive_worlds(self):
        for high, low in ((9, 1), (7, 3), (11, 1), (6, 6), (8, 0), (20, 1)):
            expected = enumerate_worlds(high, low)
            actual = tables(high / 20, low / 20)
            for x, y in zip(actual, expected, strict=True):
                self.assertEqual(x.dtype, np.float64)
                np.testing.assert_array_equal(x, y)
            np.testing.assert_allclose(actual[0].sum(axis=(2, 3)), 1.0, atol=1e-15)

    def test_regime_and_probe_exchangeability(self):
        likelihood, posterior = tables(0.45, 0.05)
        reversed_table = tables(0.05, 0.45)
        np.testing.assert_array_equal(likelihood, reversed_table[0])
        np.testing.assert_array_equal(posterior, reversed_table[1])
        np.testing.assert_array_equal(likelihood, likelihood.transpose(1, 0, 3, 2))
        np.testing.assert_array_equal(
            posterior, posterior.transpose(1, 0, 3, 2, 4)[..., [1, 0, 2, 3]]
        )
        self.assertEqual(posterior[1, 1, 0, 1, 3], 0.5)
        self.assertGreater(posterior[1, 1, 1, 1, 3], 0.5)
        self.assertLess(posterior[1, 1, 0, 0, 3], 0.5)
        np.testing.assert_array_equal(posterior[0, 0, :, :, 3], 0.5)

    def test_equal_rates_remove_cross_group_information(self):
        _, posterior = tables(0.3, 0.3)
        np.testing.assert_array_equal(posterior[..., 2], 9 / 58)
        np.testing.assert_array_equal(posterior[..., 3], 0.5)
        np.testing.assert_array_equal(posterior[1, :, 1, :, 0], 0.9)
        np.testing.assert_array_equal(posterior[1, :, 0, :, 0], 0.1)

    def test_invalid_or_unidentifiable_cells(self):
        for args in ((0, 0), (1, 1), (1, 0), (0, 1), (1.1, 0.5), (0, -0.1)):
            with self.assertRaises(ValueError):
                tables(*args)
