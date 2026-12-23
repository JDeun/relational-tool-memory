"""Synthetic checks for independent policies across two destinations."""

import unittest

import numpy as np
from rtm_repair_memodayboth_grade import grade, recount


def _fixture(arms=2):
    days = np.arange(32, dtype=np.int64) % 8
    pairs = np.column_stack((days, (days + 3) % 8))
    target = np.tile(pairs[:, [0, 0, 0, 1, 1, 0, 1, 1]].T, (64, 1))
    pred = np.broadcast_to(target, (2, 3, arms, 512, 32)).copy()
    return pred, pairs, target


def _both(pred, pairs):
    first, other = grade(pred, pairs), recount(pred, pairs)
    assert first.keys() == other.keys()
    for key, value in first.items():
        np.testing.assert_array_equal(value, other[key], strict=True, err_msg=key)
    return first


class IndependentPolicyTest(unittest.TestCase):
    def test_constant_policy_and_reversal(self):
        pred, pairs, target = _fixture(4)
        pred[:, :, 1] = pairs[:, 0]
        pred[:, :, 2, 1::2] = target[::2]
        # An actual reversal chooses the other candidate even if A already used 1.
        pred[:, :, 3, 1::2] = np.where(
            target[::2] == pairs[:, 0], pairs[:, 1], pairs[:, 0]
        )
        result = _both(pred, pairs)
        np.testing.assert_array_equal(result["target"], target)
        expected = [[1, 0.5, 0.75, 0.75], [1, 0.5, 1, 0], [1, 0, 0, 1]]
        np.testing.assert_array_equal(result["rate"], [expected, expected])
        self.assertEqual(result["bySeed"].shape, (2, 3, 3, 4))
        self.assertEqual(result["byLanguage"].shape, (2, 2, 3, 4))
        self.assertEqual(result["interval"].shape, (2, 3, 3, 2))
        for bound in range(2):
            np.testing.assert_array_equal(
                result["interval"][..., bound], result["delta"]
            )

    def test_destination_errors_count_once_per_policy_order_pair(self):
        pred, pairs, target = _fixture()
        # One template, language 1, rules 0/0 (both wrong) and 0/1 (one wrong).
        pred[1, 2, 0, 8:11, 7] = (target[8:11, 7] + 1) % 8
        result = _both(pred, pairs)
        miss = np.array([3 / 16384, 1 / 4096, 1 / 4096])
        np.testing.assert_allclose(result["bySeed"][1, 2, :, 0], 1 - miss)
        np.testing.assert_array_equal(result["bySeed"][1, :2], 1)
        np.testing.assert_array_equal(result["byLanguage"][1, 0], 1)
        np.testing.assert_allclose(result["byLanguage"][1, 1, :, 0], 1 - 2 * miss / 3)
        np.testing.assert_array_equal(result["delta"][0], 0)
        np.testing.assert_allclose(result["delta"][1, :, 0], -miss / 3)
        self.assertEqual(result["interval"].shape, (2, 3, 1, 2))

    def test_crossed_draws_and_arm_order(self):
        pred, pairs, target = _fixture(3)
        wrong = (target + 1) % 8
        pred[:, :, 1, : 11 * 16, :5] = wrong[: 11 * 16, :5]
        pred[:, :, 2, 11 * 16 :, 5:] = wrong[11 * 16 :, 5:]
        result = _both(pred, pairs)
        draw = np.random.default_rng(864503).integers(32, size=(4096, 2, 32))
        a = (draw[:, 0] < 11).mean(axis=1)
        b = (draw[:, 1] < 5).mean(axis=1)
        for i, samples in enumerate((a * b, (1 - a) * (1 - b))):
            bounds = np.quantile(samples, [0.025, 0.975])
            np.testing.assert_allclose(
                result["interval"][:, :, i], np.tile(bounds, (2, 3, 1))
            )
        np.testing.assert_array_equal(
            result["delta"], np.tile([11 * 5 / 1024, 21 * 27 / 1024], (2, 3, 1))
        )

    def test_randomized_recount(self):
        pred, pairs, target = _fixture(5)
        rng = np.random.default_rng(77)
        change = rng.random(pred.shape) < 0.37
        pred[change] = rng.integers(8, size=change.sum())
        result = _both(pred, pairs)
        np.testing.assert_array_equal(
            result["rate"][:, 0], (pred == target).mean(axis=(1, 3, 4))
        )

    def test_invalid_data(self):
        pred, pairs, _ = _fixture()
        for f in (grade, recount):
            for invalid in (
                pred[0],
                pred[:1],
                pred[:, :2],
                pred[:, :, :1],
                pred[..., :-1, :],
                pred[..., :-1],
                pred.astype(np.int32),
                pred + 1,
                pred - 1,
            ):
                with self.assertRaises(ValueError):
                    f(invalid, pairs)
            for invalid in (pairs.T, pairs[:, [0, 0]], pairs.astype(float), pairs + 8):
                with self.assertRaises(ValueError):
                    f(pred, invalid)


if __name__ == "__main__":
    unittest.main()
