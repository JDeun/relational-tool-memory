"""Synthetic R8127 raw replay checks, including the half-scaled paired ridge."""

import unittest

import numpy as np
from rtm_repair_memopairwrite_decide import decide
from rtm_repair_memopairwrite_raw import actions
from test_repair_memopairwrite_decide import fixture


def _one(model, args):
    logits, sim, choices, weights, scale, keys, train = args
    slot, single, external = weights[model]
    return (
        {
            "amountLogits": logits[model],
            "choices": choices[model],
            "sim": sim[model],
            "scale": scale[model],
            "slot_router": slot,
            "single_router": single,
            "external_router": external,
        },
        keys,
        train,
    )


class RawReplay(unittest.TestCase):
    def test_analytic_ridges_and_ties(self):
        x, keys, train = _one(0, fixture())
        x["amountLogits"][..., 7] = 50
        x["amountLogits"][:512, 3, 6] = 1
        margin = np.zeros((2, 32, 4, 2, 2, 14))
        # One informative feature of amplitude 3/4 or -1/4, and a common
        # offset of 1/4 that vanishes from the paired features.
        left = margin[0, 0, 1, 0, 0]
        left[:3] = [1, -0.5, 0.375]
        left[6:] = [0.125, 128 * 16 / (257 * 5), 256 / 257, 8, 0.75, -4, 1, -5]
        right = margin[0, 0, 1, 0, 1]
        right[:] = -left
        right[12] = 0.25
        result = actions(x, keys, train, margin)
        self.assertEqual(result.shape, (2, 32, 4, 2, 2, 22))
        self.assertEqual(result.dtype, np.int64)
        np.testing.assert_array_equal(result[0, ..., 3], 7)
        np.testing.assert_array_equal(result[1, ..., :8], 6)
        np.testing.assert_array_equal(result[0, 0, 1, 0, :, 21], [7, 6])
        np.testing.assert_array_equal(result[0, 0, 1, 0, :, 20], [6, 6])
        # On the other display all comparisons tie, with reversed records.
        np.testing.assert_array_equal(result[0, 0, 1, 1, :, 8], [7, 6])
        np.testing.assert_array_equal(result[0, 0, 1, 1, :, 20], [7, 7])

    def test_dense_features_and_exclusion_of_uninformative_rows(self):
        args = fixture()
        rng = np.random.default_rng(716)
        logits, sim, choices, weights, scale, keys, train = args
        for x in (sim, logits, choices, weights):
            x[:] = rng.uniform(-1, 1, size=x.shape)
        scale[:] = rng.uniform(0.1, 1, size=scale.shape)
        expected = decide(*args)
        equal = keys[:512, 5] == keys[:512, 7]
        train[equal] = 13 - train[equal]
        sim[:, np.flatnonzero(equal)] = 0
        for model in (0, 1):
            actual = actions(*_one(model, args), expected["directMargin"][model])
            np.testing.assert_array_equal(actual, expected["amount"][model])

    def test_detect_corruption_of_all_direct_columns(self):
        args = fixture()
        margin = decide(*args)["directMargin"][0]
        x, keys, train = _one(0, args)
        for column in range(14):
            bad = margin.copy()
            bad[0, 0, 1, 0, :, column] += np.array([1e-5, -1e-5])
            with (
                self.subTest(column=column),
                self.assertRaisesRegex(AssertionError, "directMargin"),
            ):
                actions(x, keys, train, bad)

    def test_invalid_inputs(self):
        args = fixture()
        margin = decide(*args)["directMargin"][0]
        x, keys, train = _one(0, args)
        with self.assertRaises(ValueError):
            actions(x, keys, np.tile(train, 3), margin)
        with self.assertRaises(ValueError):
            actions(x, keys, train, margin.astype(np.float32))
        x["amountLogits"][0, 0, 6] = np.nan
        with self.assertRaises(ValueError):
            actions(x, keys, train, margin)
