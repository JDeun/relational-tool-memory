"""Synthetic tests for R8125 per-display margins and quantity readout."""

import unittest

import numpy as np
from rtm_repair_memopairwrite_decide import NAMES, decide


def fixture():
    g, state, order, request = np.indices((32, 4, 2, 2)).reshape(4, -1)
    flips = np.column_stack((state // 2, state % 2))
    keys = np.zeros((512, 8), np.int64)
    keys[:, 0] = g % 2
    keys[:, 1:3] = 1
    keys[:, 5::2] = flips
    keys[order == 1, 5::2] = flips[order == 1, ::-1]
    train = 6 + (g % 2 ^ flips[np.arange(512), request])
    sim = np.zeros((2, 1536, 2, 6), np.float32)
    # Northern raw margins have a shared offset; subtracting the companion
    # and dividing by two yields symmetric training features of +/-0.5.
    sim[:, :512, 0, 0] = np.where(request == order, 0.75, -0.25)
    sim[:, 516, 0, :3] = [0.75, -0.25, 0.5]
    sim[:, 517, 0, :3] = [-0.25, 0.25, 0.125]
    choices = np.zeros((2, 1024, 2), np.float32)
    choices[:, 4:6] = [[1, 3], [4, 1]]
    scale = np.ones((2, 6), np.float32)
    scale[:, :3] = [0.25, 0.125, 0.5]
    weights = np.zeros((2, 3, 6), np.float32)
    weights[:, 0, 0] = [2, -2]
    weights[:, 1, 2] = 1
    weights[:, 2, 1] = 1
    logits = np.zeros((2, 1024, 8, 8), np.float32)
    return logits, sim, choices, weights, scale, np.tile(keys, (3, 1)), train


class TestPairWrite(unittest.TestCase):
    def test_margins_and_order_isolation(self):
        out = decide(*fixture())
        margin = out["directMargin"]
        self.assertEqual(margin.shape, (2, 2, 32, 4, 2, 2, 14))
        self.assertEqual(margin.dtype, np.float64)
        self.assertEqual(len(set(NAMES)), 22)
        amount = out["amount"]
        self.assertEqual(amount.shape, (2, 2, 32, 4, 2, 2, 22))
        self.assertEqual(amount.dtype, np.int64)
        first = np.array(
            [
                1,
                -0.5,
                0.375,
                0,
                0,
                0,
                0.75 / 6,
                128 / (257 * 5 / 16),
                256 / 257,
                8,
                0.75,
                -4,
                1,
                -5,
            ]
        )
        second = -first
        second[12] = 0.25
        np.testing.assert_allclose(
            margin[0, 0, 0, 1, 0], [first, second], rtol=0, atol=1e-14
        )
        self.assertEqual(margin[1, 0, 0, 1, 0, 0, 9], -8)
        np.testing.assert_array_equal(margin[:, :, 0, 1, 1], 0)
        np.testing.assert_array_equal(margin[:, 1], 0)
        # Single-direct picks the first card twice. Paired comparison
        # uses different cards. The separate choice logits reverse them.
        np.testing.assert_array_equal(amount[0, 0, 0, 1, 0, :, 20], [6, 6])
        np.testing.assert_array_equal(amount[0, 0, 0, 1, 0, :, 18], [6, 7])
        np.testing.assert_array_equal(amount[0, 0, 0, 1, 0, :, 21], [7, 6])

    def test_ties_and_neural_decision(self):
        inputs = fixture()
        logits = inputs[0]
        logits[:, 512:, 0, 6] = 2
        logits[:, 512:, 1, 5] = 2
        logits[1, 512:, 2, 6] = 1
        logits[..., 7] = 100
        amount = decide(*inputs)["amount"]
        np.testing.assert_array_equal(amount[:, 0, ..., :8], 6)
        np.testing.assert_array_equal(amount[:, 1, ..., 0], 7)
        np.testing.assert_array_equal(amount[:, 1, ..., 1], 6)
        np.testing.assert_array_equal(amount[1, 1, ..., 2], 7)
        for state, (a, b) in enumerate(((6, 6), (6, 7), (7, 6), (7, 7))):
            for order, pair in enumerate(((a, b), (b, a))):
                row = amount[0, 1, 0, state, order, :, 8:]
                expected = np.tile(pair, (14, 1)).T
                expected[1, 12] = pair[0]
                np.testing.assert_array_equal(row, expected)

    def test_informative_rows_only(self):
        inputs = fixture()
        _, sim, _, _, _, keys, train = inputs
        expected = decide(*inputs)["directMargin"]
        equal = keys[:512, 5] == keys[:512, 7]
        sim[:, np.flatnonzero(equal)] = 0.85
        train[equal] = 13 - train[equal]
        np.testing.assert_array_equal(decide(*inputs)["directMargin"], expected)
        train[~equal] = 13 - train[~equal]
        expected[..., 7:9] *= -1
        np.testing.assert_array_equal(decide(*inputs)["directMargin"], expected)

    def test_double_precision_and_bad_inputs(self):
        inputs = fixture()
        inputs[1][0, 512, :, 4] = [1, -(2**-25)]
        inputs[2][0, 0] = [1, -(2**-25)]
        margin = decide(*inputs)["directMargin"]
        np.testing.assert_array_equal(margin[0, 0, 0, 0, 0, 0, [4, 13]], 1 + 2**-25)
        for i in range(7):
            args = list(fixture())
            if i < 4:
                args[i].flat[0] = np.nan
            elif i == 4:
                args[i].flat[0] = 0
            elif i == 5:
                args[i][512, 0] ^= 1
            else:
                args[i] = np.tile(args[i], 3)
            with self.subTest(index=i), self.assertRaises(ValueError):
                decide(*args)
