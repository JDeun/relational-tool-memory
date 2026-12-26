"""R8096 synthetic outcomes for recheck propagation and exact sampling tails."""

import unittest
from math import comb

import numpy as np
from rtm_repair_memotopiccheck_metrics import evaluate


def fixture():
    rows = np.arange(256, 512).reshape(32, 8)[:, 4:]
    lane = np.arange(32) // 2 % 2
    bit = np.arange(32) % 2
    keys = np.zeros((512, 8), dtype=np.int8)
    keys[rows, 3] = lane[:, None]
    target = np.zeros((512, 2), dtype=np.int64)
    target[rows, 0] = lane[:, None]
    target[rows, 1] = 6 + (bit[:, None] ^ np.arange(4) % 2)
    action = np.broadcast_to(target[rows][None, :, :, None], (2, 32, 4, 15, 2)).copy()
    selected = np.zeros((2, 32, 7), dtype=bool)
    selected[:, :8] = True
    return {"keys": keys, "target": target}, {"action": action, "selected": selected}


def receipts(x):
    return np.where(x["selected"], np.arange(32)[None, :, None] % 2, -1)


class TopicCheckMetrics(unittest.TestCase):
    def test_corrected_rows_and_other_actions(self):
        d, x = fixture()
        a = x["action"]
        # Give each of the first four actions a different single bad row.
        for i in range(4):
            a[:, :, i, i, 0] ^= 1
        a[:, :, :, 4, 1] = 8
        saved = a.copy()
        z = evaluate(d, x, receipts(x))
        np.testing.assert_array_equal(a, saved)
        self.assertEqual(z["base"].shape, (2, 32, 15))
        for key in ("full", "partial"):
            self.assertEqual(z[key].shape, (2, 32, 7, 15))
            self.assertEqual(z[key].dtype, bool)
            np.testing.assert_array_equal(z[key][:, 8:, :, :5], False)
            np.testing.assert_array_equal(z[key][..., 5:], True)
        np.testing.assert_array_equal(z["base"][..., :5], False)
        np.testing.assert_array_equal(z["full"][:, :8], True)
        np.testing.assert_array_equal(
            z["partial"][:, :8, :, :5],
            np.tile([True, False, True, False, False], (2, 8, 7, 1)),
        )
        np.testing.assert_array_equal(
            z["expectation"], np.tile([8] * 5 + [32] * 10, (2, 1))
        )
        np.testing.assert_array_equal(z["p"], [1, 1])

    def test_receipt_not_oracle(self):
        d, x = fixture()
        r = receipts(x)
        r[0, 0, 3] ^= 1
        z = evaluate(d, x, r)
        for field in ("full", "partial"):
            expected = np.ones((2, 32, 7, 15), bool)
            expected[0, 0, 3] = False
            np.testing.assert_array_equal(z[field], expected)
        np.testing.assert_array_equal(z["p"], [1, 1])
        np.testing.assert_array_equal(z["pass"], False)

    def test_exact_tails_and_cutoffs(self):
        d, x = fixture()
        x["action"][:, :16, 1, 0, 1] = 1
        s = x["selected"]
        s[:] = False
        # Among sixteen failures, seven hits pass but six miss the tail cutoff.
        for model, hits in enumerate((7, 6)):
            s[model, :hits, 0] = True
            s[model, 16 : 24 - hits, 0] = True
        s[:, :4, 1:6] = True
        s[:, 16:20, 1:6] = True
        s[:, :8, 6] = True  # The sampled random selector may win outright.
        z = evaluate(d, x, receipts(x))
        self.assertEqual(z["p"].dtype, np.float64)
        self.assertEqual(z["expectation"].dtype, np.float64)
        np.testing.assert_array_equal(z["p"], np.array([195910, 1156870]) / comb(32, 8))
        np.testing.assert_array_equal(z["expectation"][:, 0], [20, 20])
        np.testing.assert_array_equal(z["pass"], [True, False])
        # The fifth signal control counts. Two extra successes suffice, one does not.
        for hits in (5, 6):
            s[0, hits - 1, 5], s[0, hits + 11, 5] = True, False
            z = evaluate(d, x, receipts(x))
            self.assertEqual(z["pass"][0], hits == 5)

    def test_bad_budget_and_values(self):
        d, x = fixture()
        r = receipts(x)
        for invalid in (r.astype(float), r[:, :, :6], np.maximum(r, 0), r * 2):
            with self.assertRaises(ValueError):
                evaluate(d, x, invalid)
        x["selected"][1, 0, 2] = False
        with self.assertRaises(ValueError):
            evaluate(d, x, receipts(x))
        x["selected"][1, 0, 2] = True
        x["action"][0, 0, 0, 0, 1] = 0
        with self.assertRaises(ValueError):
            evaluate(d, x, receipts(x))
