"""Synthetic source-following, true-date and correction checks."""

import unittest

import numpy as np
import rtm_repair_memodaybranch_grade as stats


def fixture():
    ids = np.arange(64)
    future = ((ids[:, None] + np.arange(8)) % 8).reshape(64, 4, 2)
    source = ids % 2
    target = future[ids, :, source]
    choice, first = source.copy(), source.copy()
    choice[:8] ^= 1
    first[:16] ^= 1
    arithmetic = (3 * ids + 2) % 8
    pred = np.empty((64, 7, 5), dtype=np.int64)
    pred[:, 0, :4] = future[..., 0]
    pred[:, 1:3, :4] = pred[:, 3:5, :4] = future.swapaxes(1, 2)
    pred[:, 5, :4] = future[ids, :, 1 - choice]
    pred[:, 6, :4] = future[ids, :, choice]
    pred[..., 4] = arithmetic[:, None]
    return pred, choice, first, future, source, target, arithmetic


class BranchTest(unittest.TestCase):
    def check_both(self, args):
        out = stats.grade(*args)
        other = stats.recount(*args)
        self.assertEqual(out.keys(), other.keys())
        for key, value in out.items():
            np.testing.assert_array_equal(value, other[key], strict=True, err_msg=key)
        return out

    def test_known_source_is_distinct_from_followed_source(self):
        out = self.check_both(fixture())
        np.testing.assert_array_equal(
            out["instructed"], [[256, 0], [256, 256], [256, 256]]
        )
        np.testing.assert_array_equal(out["joint"], [0, 256, 256])
        np.testing.assert_array_equal(out["complete"], [0, 64, 64])
        np.testing.assert_array_equal(out["pooled"], [0.5, 1, 1])
        np.testing.assert_array_equal(out["delta"], [0, 0.5])
        np.testing.assert_array_equal(
            out["truth"], [128, 192, 224, 224, 32, 224, 192, 224]
        )
        np.testing.assert_array_equal(out["arithmetic"], [64, 64, 64])
        np.testing.assert_array_equal(out["arithBoth"], [128, 128, 128])
        np.testing.assert_array_equal(out["extra"], [256, 256])
        self.assertEqual(out["opposite"], 256)
        self.assertEqual(out["restored"], 256)
        self.assertEqual(out["stale"], 224)
        self.assertEqual(out["fixed"], 224)
        self.assertEqual(out["lost"], 32)
        self.assertTrue(out["gate"])

    def test_both_arithmetic_gates_and_restoration(self):
        # One loss in 64 passes the 2-point tolerance. Two losses fail the
        # chosen branch gate even though the pooled loss is still acceptable.
        args = fixture()
        pred, choice = args[:2]
        pred[0, 1 + choice[0], 4] ^= 1
        self.assertTrue(self.check_both(args)["gate"])
        pred[1, 1 + choice[1], 4] ^= 1
        out = self.check_both(args)
        self.assertEqual(out["arithBoth"][1], 126)
        self.assertFalse(out["gate"])
        args = fixture()
        pred, choice = args[:2]
        pred[np.arange(3), 2 - choice[:3], 4] ^= 1
        out = self.check_both(args)
        self.assertEqual(out["arithmetic"][1], 64)
        self.assertEqual(out["arithBoth"][1], 125)
        self.assertFalse(out["gate"])
        args = fixture()
        args[0][63, 6, 3] ^= 1
        out = self.check_both(args)
        self.assertEqual(out["restored"], 255)
        self.assertFalse(out["gate"])

    def test_explicit_gap_and_policy_success_thresholds(self):
        for misses, passes in ((10, True), (11, False)):
            args = fixture()
            pred, choice = args[:2]
            pred[:misses, 1, 0] ^= 1
            pred[:, 6] = pred[np.arange(64), 1 + choice]
            self.assertEqual(self.check_both(args)["gate"], passes)
        for count, passes in ((25, True), (26, False)):
            args = fixture()
            pred, choice = args[:2]
            ids = np.arange(count)
            pred[ids, 1 + ids % 2, 0] ^= 1
            pred[:, 3:5] = pred[:, 1:3]
            pred[:, 6] = pred[np.arange(64), 1 + choice]
            out = self.check_both(args)
            self.assertEqual(out["complete"][1], 64 - count)
            self.assertEqual(out["gate"], passes)

    def test_random_recount(self):
        args = fixture()
        pred = args[0]
        pred[:] = np.random.default_rng(92).integers(8, size=pred.shape)
        out = self.check_both(args)
        self.assertEqual(out["fixed"] - out["lost"], out["truth"][5] - out["truth"][4])
        self.assertFalse(out["gate"])

    def test_invalid_fields(self):
        args = fixture()
        for fn in (stats.grade, stats.recount):
            for index, field in enumerate(args):
                for bad in (field[:-1], field.astype(float), field + 8):
                    values = list(args)
                    values[index] = bad
                    with self.assertRaises(ValueError):
                        fn(*values)
            with self.assertRaises(ValueError):
                fn(*args[:5], args[5] ^ 1, args[6])
            with self.assertRaises(ValueError):
                fn(*args[:3], args[3][..., [0, 0]], *args[4:])
