"""Synthetic checks for independent service changes and paired decisions."""

import unittest

import numpy as np
from rtm_repair_memodriftpair_decide import decide
from test_repair_memotopicfresh_decide import fixture as northern_fixture


def fixture():
    _, source, weights, scale, old, train = northern_fixture()
    group, state, order, query = np.indices((32, 4, 2, 2)).reshape(4, -1)
    flipped = np.column_stack((state // 2, state % 2))
    history = np.column_stack((group % 2, (group // 2) % 2))
    past = 1 - group % 2
    records = np.stack((history, history ^ flipped), -1)
    records[order == 1] = records[order == 1, ::-1]
    south = np.column_stack(
        (past, np.ones((512, 2), int), group % 2, records.reshape(512, 4))
    )
    keys = np.vstack((old[:256], south))
    sim = np.zeros((2, 768, 2, 6), np.float32)
    sim[:, :256] = source[:, :256]
    sim[:, 256 + np.arange(512), order ^ query, :3] = [0.5, -0.25, 0.125]
    logits = np.zeros((2, 512, 9, 8), np.float32)
    return logits, sim, weights, scale, keys, train


class TestDriftPairDecide(unittest.TestCase):
    def test_counterfactual_scores_and_restore(self):
        inputs = fixture()
        logits = inputs[0]
        logits[:, 0, :, 6] = [3, 5, 1, 8, 2, -3, 4, 1, 3]
        logits[:, 2, :, 6] = [2, 1, 3, 6, 4, -1, 5, 7, 2]
        logits[:, 12, 2, 6], logits[:, 14, 2, 6] = 3, 9
        logits[0, 511, 8, 0] = 1  # Even an unused quantity breaks restoration.
        out = decide(*inputs)
        for k, shape, dtype in (
            ("neural", (2, 32, 4, 2, 8), np.float64),
            ("binding", (2, 32, 4, 10), np.float64),
            ("amount", (2, 32, 4, 2, 19), np.int64),
            ("restored", (2,), np.bool_),
        ):
            self.assertEqual(out[k].shape, shape)
            self.assertEqual(out[k].dtype, dtype)
        np.testing.assert_array_equal(out["restored"], [False, True])
        np.testing.assert_array_equal(
            out["neural"][0, 0, 0, 0], [-1, -8, 8, 1, 5, 4, 14, -4]
        )
        np.testing.assert_array_equal(
            out["amount"][0, 0, 0, 0, :9], [6, 6, 7, 7, 7, 7, 7, 6, 7]
        )
        self.assertEqual(out["neural"][0, 0, 3, 0, 1], 8)
        np.testing.assert_array_equal(out["amount"][0, 0, 0, 1, :9], 6)
        # On ties the independent neural arms choose six and only the
        # complementary baseline assigns seven to the second request.
        np.testing.assert_array_equal(out["amount"][1, 1, :, :, :8], 6)
        np.testing.assert_array_equal(out["amount"][1, 1, 0, :, 8], [6, 7])

    def test_binding_and_independent_changes(self):
        out = decide(*fixture())
        expected = 4 * np.array(
            [0.5, -0.25, 0.125, 0, 0, 0, 0.25 / 6, 128 / 129, 4, -6]
        )
        np.testing.assert_allclose(out["binding"][0, 0], [expected] * 4, atol=1e-14)
        self.assertEqual(out["binding"][1, 0, 0, 8], -16)
        q = out["amount"][0, ..., 9:]
        forward = np.array([[7, 7], [7, 6], [6, 7], [6, 6]])
        # Channel three ties, so it also follows the first display.
        for arm in (0, 2, 3, 4, 5, 6, 7, 8):
            np.testing.assert_array_equal(q[0, :, :, arm], forward)
            np.testing.assert_array_equal(q[1, :, :, arm], 13 - forward)
        for arm in (1, 9):
            np.testing.assert_array_equal(q[0, :, :, arm], forward[:, ::-1])

    def test_subtract_in_double_and_fit_north_only(self):
        inputs = fixture()
        logits, sim, _, _, _, train = inputs
        logits[0, 0, 0, 5:7] = [-(2**-25), 1]
        logits[0, 0, 1, 6] = 1
        sim[0, 256, :, 3] = [1, -(2**-25)]
        out = decide(*inputs)
        self.assertEqual(out["neural"][0, 0, 0, 0, 0], 2**-25)
        self.assertEqual(out["binding"][0, 0, 0, 3], 1 + 2**-25)
        mask = train[:, 1] < 8
        train[mask, 1] = 13 - train[mask, 1]
        out["binding"][..., 7] *= -1
        np.testing.assert_array_equal(out["binding"], decide(*inputs)["binding"])

    def test_reject_misalignment_and_southern_labels(self):
        for i in range(6):
            with self.subTest(index=i):
                inp = list(fixture())
                if i < 3:
                    inp[i].flat[0] = np.nan
                elif i == 3:
                    inp[i].flat[0] = 0
                elif i == 4:
                    inp[i][256:260], inp[i][260:264] = (
                        inp[i][260:264].copy(),
                        inp[i][256:260].copy(),
                    )
                else:
                    inp[i] = np.tile(inp[i], (3, 1))
                with self.assertRaises(ValueError):
                    decide(*inp)
