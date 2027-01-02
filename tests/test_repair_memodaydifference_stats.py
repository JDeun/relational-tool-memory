"""Synthetic paired source-following checks at the preregistered cutoffs."""

import unittest

import numpy as np
import rtm_repair_memodaydifference_stats as stats


def fixture():
    future = np.tile(np.arange(8, dtype=np.int64).reshape(4, 2), (64, 1, 1))
    choice = np.arange(64, dtype=np.int64) % 2
    target = future[np.arange(64), :, choice]
    pred = np.broadcast_to(future, (2, 5, 64, 4, 2)).copy()
    pred[:, 4, :, :, 1] = future[..., 0]
    return pred, future, choice, target


class DifferenceTest(unittest.TestCase):
    def check_both(self, args):
        out = stats.effects(*args)
        other = stats.recount(*args)
        self.assertEqual(out.keys(), other.keys())
        for key, values in out.items():
            np.testing.assert_array_equal(values, other[key], strict=True, err_msg=key)
        return out

    def test_whole_templates_shared_between_metrics(self):
        args = fixture()
        pred, _, choice, _ = args
        # Reverse two complete templates. The second condition reverses just one.
        pred[0, 0, :16] ^= 1
        pred[1, 0, :8] ^= 1
        choice[:8] ^= 1
        out = self.check_both(args)
        np.testing.assert_array_equal(out["instructed"][0, 0], [192, 192])
        np.testing.assert_array_equal(out["joint"][:, 0], [192, 224])
        np.testing.assert_array_equal(out["complete"][:, 0], [48, 56])
        np.testing.assert_array_equal(out["truth"][:, 1], [224, 224])
        np.testing.assert_array_equal(out["truth"][:, 0], [224, 256])
        np.testing.assert_array_equal(out["truth"][:, 4], [128, 128])
        np.testing.assert_array_equal(
            out["delta"], [[0.25, 0.25, 0], [0.125, 0.125, -0.125]]
        )
        np.testing.assert_array_equal(out["improved"], [True, False])
        np.testing.assert_array_equal(out["criteria"], [True, True])
        draws = np.random.default_rng(875001).integers(8, size=(4096, 8))
        a = (draws == 0).mean(axis=1)
        b = (draws == 1).mean(axis=1)
        samples = np.stack((a + b, a + b, b - a, a, a, -a), axis=1)
        expected = np.quantile(samples, [0.025, 0.975], axis=0).T.reshape(2, 3, 2)
        np.testing.assert_array_equal(out["interval"], expected)

    def test_improvement_requires_both_five_point_gains(self):
        args = fixture()
        pred = args[0].reshape(2, 5, 256, 2)
        pred[:, 0, :13] ^= 1
        pred[1, 0, 12, 1] ^= 1
        out = self.check_both(args)
        np.testing.assert_array_equal(out["improved"], [True, False])
        np.testing.assert_array_equal(
            out["delta"][:, :2] * [512, 256], [[26, 13], [25, 13]]
        )
        # Two partly corrected rows raise adherence while both remain non-joint.
        pred[1, 0, 12:14] = pred[1, 1, 12:14] ^ 1
        pred[1, 1, 12:14, 1] ^= 1
        out = self.check_both(args)
        np.testing.assert_array_equal(out["delta"][1, :2] * [512, 256], [26, 12])
        self.assertFalse(out["improved"][1])

    def test_policy_and_per_source_thresholds(self):
        args = fixture()
        pred = args[0]
        for i, count in enumerate((25, 26)):
            p = np.arange(count)
            pred[i, 1, p, 0, p % 2] ^= 1
        pred[:, 3] = pred[:, 1]
        out = self.check_both(args)
        np.testing.assert_array_equal(out["complete"][:, 1], [39, 38])
        np.testing.assert_array_equal(out["criteria"], [True, False])
        args = fixture()
        flat = args[0].reshape(2, 5, 256, 2)
        flat[0, 1, :25, 0] ^= 1
        flat[1, 1, :26, 1] ^= 1
        flat[:, 3] = flat[:, 1]
        out = self.check_both(args)
        np.testing.assert_array_equal(out["instructed"][:, 1], [[231, 256], [256, 230]])
        np.testing.assert_array_equal(out["criteria"], [True, False])

    def test_explicit_comparison_is_one_sided(self):
        args = fixture()
        flat = args[0].reshape(2, 5, 256, 2)
        flat[0, 1, :10, 0] ^= 1
        flat[1, 1, :11, 1] ^= 1
        np.testing.assert_array_equal(self.check_both(args)["criteria"], [True, False])
        flat[:, 3] ^= 1
        np.testing.assert_array_equal(self.check_both(args)["criteria"], [True, True])

    def test_random_replay_and_invalid_inputs(self):
        args = fixture()
        rng = np.random.default_rng(337)
        args[0][0] = rng.integers(8, size=args[0][0].shape)
        args[0][1] ^= rng.integers(2, size=args[0][1].shape)
        self.check_both(args)
        for fn in (stats.effects, stats.recount):
            for index, field in enumerate(args):
                for bad in (field[1:], field.astype(float), field + 8):
                    vals = list(args)
                    vals[index] = bad
                    with self.assertRaises(ValueError):
                        fn(*vals)
