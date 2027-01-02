"""Synthetic paired quantity and allocation tests for R8101."""

import unittest

import numpy as np
from rtm_repair_memotopicfresh_decide import decide


def fixture():
    row = np.arange(384)
    swapped = row % 4 >= 2
    ambiguous = (row >= 256) | swapped
    keys = np.zeros((384, 8), np.int64)
    keys[:, 0] = keys[:, 2] = 1
    keys[:, 1] = ambiguous
    keys[:, 5], keys[:, 7] = swapped, ~swapped
    train = np.zeros((256, 2), np.int64)
    train[:, 1] = np.where(ambiguous[:256], 7 - row[:256] % 2, 8)
    # The only informative northern channel is +/-0.5 on 128 examples.
    sim = np.zeros((2, 384, 2, 6), np.float32)
    sim[:, :256, 0, 0] = np.where(row[:256] % 2, 0.5, -0.5)
    sim[:, 256:258, 0, :3] = [0.5, -0.25, 0.125]
    sim[:, 258:260, 1, :3] = [0.5, -0.25, 0.125]
    weights = np.zeros((2, 2, 6), np.float32)
    weights[:, 0, 0] = [2, -2]
    weights[:, 1, 1] = 3
    scale = np.ones((2, 6), np.float32)
    scale[:, :3] = [0.25, 0.125, 0.5]
    logits = np.zeros((2, 128, 6, 8), np.float32)
    logits[:, :4, 0, 6] = [1, 2, 3, -1]
    return logits, sim, weights, scale, keys, train


class TestFreshDecide(unittest.TestCase):
    def test_separate_pool_and_complement(self):
        out = decide(*fixture())
        for k, shape, dtype in (
            ("score", (2, 32, 4, 16), np.float64),
            ("contrast", (2, 32, 16), np.float64),
            ("amount", (2, 32, 4, 16, 3), np.int64),
            ("selected", (2, 32, 16), np.bool_),
        ):
            self.assertEqual(out[k].shape, shape)
            self.assertEqual(out[k].dtype, dtype)
        np.testing.assert_array_equal(out["score"][0, 0, :, 0], [1, 2, 3, -1])
        self.assertEqual(out["contrast"][0, 0, 0], 3)
        np.testing.assert_array_equal(
            out["amount"][0, 0, :, 0].T, [[7, 7, 7, 6], [7, 7, 7, 7], [7, 6, 7, 6]]
        )
        np.testing.assert_array_equal(
            out["amount"][0, 1, :, 0].T, [[6, 6, 6, 6], [6, 6, 6, 6], [6, 7, 6, 7]]
        )

    def test_oriented_direct_columns_and_ridge(self):
        inputs = fixture()
        score = decide(*inputs)["score"]
        expected = [0.5, -0.25, 0.125, 0, 0, 0, 0.25 / 6, 128 / 129, 4, -6]
        np.testing.assert_allclose(score[0, 0, :, 6:], [expected] * 4, atol=1e-14)
        self.assertEqual(score[1, 0, 0, 14], -4)
        # Reversing all ambiguous northern labels affects only the ridge fit.
        train = inputs[-1]
        train[train[:, 1] < 8, 1] = 13 - train[train[:, 1] < 8, 1]
        score[..., 13] *= -1
        np.testing.assert_allclose(decide(*inputs)["score"], score, atol=1e-14)

    def test_display_order_and_precision(self):
        inputs = fixture()
        logits, sim, _, _, keys, _ = inputs
        logits[0, 0, 0, 5:7] = [-(2**-25), 1]
        sim[0, 256, :, 3] = [1, -(2**-25)]
        before = decide(*inputs)
        self.assertEqual(before["score"][0, 0, 0, 0], 1 + 2**-25)
        self.assertEqual(before["score"][0, 0, 0, 9], 1 + 2**-25)
        sim[:] = sim[:, :, ::-1].copy()
        keys[:, 4:] = keys[:, [6, 7, 4, 5]]
        after = decide(*inputs)
        for field in before:
            np.testing.assert_array_equal(before[field], after[field])

    def test_budget_and_tie_priority(self):
        inputs = fixture()
        inputs[0][1, ::4, 1, 6] = np.arange(32) - 10.25
        result = decide(*inputs)["selected"]
        np.testing.assert_array_equal(result.sum(1), 8)
        priority = np.random.default_rng(809803).permutation(32)
        np.testing.assert_array_equal(
            np.flatnonzero(result[0, :, 1]), sorted(priority[:8])
        )
        np.testing.assert_array_equal(np.flatnonzero(result[1, :, 1]), np.arange(7, 15))

    def test_reject_target_leakage_and_invalid_inputs(self):
        for index in range(6):
            with self.subTest(index=index):
                values = list(fixture())
                if index < 3:
                    values[index].flat[0] = np.nan
                elif index == 3:
                    values[index].flat[0] = 0
                elif index == 4:
                    values[index][256, 1] = 0
                else:
                    values[index] = np.tile(values[index], (2, 1))
                with self.assertRaises(ValueError):
                    decide(*values)
