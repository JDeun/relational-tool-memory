"""Synthetic locker contrasts, audit policies, repair bits and arithmetic."""

import unittest

import numpy as np
import rtm_repair_memodaytransfer_more as stats


def fixture():
    idx = np.arange(64)
    source = idx % 2
    choice = np.stack((source, 1 - source, np.zeros_like(source)))
    # Repeated lockers across orders are allowed. The larger one is column A.
    future = np.tile(np.array([6, 2], dtype=np.int64), (64, 4, 1))
    target = future[idx, :, source]
    scores = np.zeros((64, 7, 5, 8), dtype=np.float32)
    scores[:, :, :4, 7] = 100
    scores[:, 1, :4, 6] = scores[:, 2, :4, 2] = 2
    scores[:, 3, :4, 2] = scores[:, 4, :4, 6] = 2
    scores[:, 5] = scores[idx, 2 - source]
    scores[:, 6] = scores[idx, 1 + source]
    arithmetic = np.full(64, 5, dtype=np.int64)
    # Each individual copy is wrong, but their average picks the right digit.
    scores[:, :, 4, 5] = 3
    scores[:, 1, 4, 0] = scores[:, 2, 4, 1] = 4
    scores[:, 3:5, 4, 2] = 3
    return scores, choice, future, target, arithmetic


class TransferTest(unittest.TestCase):
    def check_both(self, args):
        result = stats.diagnostics(*args)
        other = stats.recount(*args)
        self.assertEqual(result.keys(), other.keys())
        for key, values in result.items():
            np.testing.assert_array_equal(values, other[key], strict=True, err_msg=key)
        return result

    def test_source_and_candidate_order_and_math_average(self):
        out = self.check_both(fixture())
        np.testing.assert_array_equal(
            out["truth"],
            [[256, 0, 128], [0, 256, 128], [128, 128, 128], [256, 0, 128]],
        )
        np.testing.assert_array_equal(out["extra"], [0, 256])
        np.testing.assert_array_equal(out["arithmetic"], [64, 64, 0])
        self.assertEqual(out["restored"], 256)
        self.assertEqual(out["opposite"], 256)
        self.assertTrue(out["gate"])

    def test_tied_contrasts_choose_lower_locker_both_ways(self):
        args = fixture()
        args[0][:, :, :4] = 0
        out = self.check_both(args)
        np.testing.assert_array_equal(out["truth"][:3], 128)
        np.testing.assert_array_equal(out["extra"], 128)
        self.assertEqual(out["restored"], 256)
        self.assertEqual(out["opposite"], 256)

    def test_independent_rebuild_and_arithmetic_gate(self):
        args = fixture()
        # Tie one pair of rebuilt scores. The original preferred the high locker.
        args[0][0, 6, 2] = args[0][0, 5, 2]
        out = self.check_both(args)
        self.assertEqual(out["restored"], 255)
        self.assertEqual(out["opposite"], 256)
        np.testing.assert_array_equal(out["extra"], [0, 255])
        self.assertFalse(out["gate"])
        args = fixture()
        args[0][0, 1, 4, 0] = 6
        self.assertTrue(self.check_both(args)["gate"])
        args[0][1, 1, 4, 0] = 6
        self.assertFalse(self.check_both(args)["gate"])

    def test_random_recount(self):
        rng = np.random.default_rng(81)
        a = rng.integers(8, size=(64, 4))
        b = (a + rng.integers(1, 8, size=(64, 4))) % 8
        future = np.stack((a, b), axis=-1)
        choice = rng.integers(2, size=(3, 64))
        target = future[np.arange(64), :, rng.integers(2, size=64)]
        scores = rng.integers(-3, 4, size=(64, 7, 5, 8)).astype(np.float64)
        self.check_both((scores, choice, future, target, rng.integers(8, size=64)))

    def test_invalid_inputs(self):
        args = fixture()
        for fn in (stats.diagnostics, stats.recount):
            for index, field in enumerate(args):
                for bad in (field[:-1], field.astype(np.int32)):
                    vals = list(args)
                    vals[index] = bad
                    with self.assertRaises(ValueError):
                        fn(*vals)
            with self.assertRaises(ValueError):
                fn(args[0] + np.nan, *args[1:])
            with self.assertRaises(ValueError):
                fn(*args[:2], args[2][..., [0, 0]], *args[3:])
            with self.assertRaises(ValueError):
                fn(*args[:3], args[3] ^ 1, args[4])
