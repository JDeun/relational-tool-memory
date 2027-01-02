"""Synthetic checks for joint decisions and crossed family/account uncertainty."""

import unittest

import numpy as np
from rtm_repair_memodaystatus_grade import grade, recount


def _toy():
    rng = np.random.default_rng(247)
    status = np.stack(
        [rng.permutation([[0, 0], [1, 0], [0, 1], [1, 1]]) for _ in range(32)]
    )
    target = rng.integers(8, size=(256, 32, 4))
    pred = np.broadcast_to(target, (2, 3, 3, *target.shape)).copy()
    return pred, target, status


class TestStatusGrade(unittest.TestCase):
    def _both(self, pred, target, status):
        result = grade(pred, target, status)
        alternate = recount(pred, target, status)
        self.assertEqual(result.keys(), alternate.keys())
        for k, v in result.items():
            np.testing.assert_allclose(v, alternate[k], atol=1e-14, rtol=0, err_msg=k)
        return result

    def test_opposing_status_and_all_correct(self):
        pred, target, status = _toy()
        bad = (target + 1) % 8
        opposite = status[..., 0] != status[..., 1]
        pred[:, :, 1] = np.where(opposite, bad, target)
        pred[:, :, 2] = np.where(opposite, target, bad)
        result = self._both(pred, target, status)
        expected = np.array([[1, 0.5, 0.5], [1, 0, 1], [1, 0, 0]])
        np.testing.assert_array_equal(result["rate"], np.stack([expected] * 2))
        self.assertEqual(result["interval"].shape, (2, 3, 2, 2))
        for side in range(2):
            np.testing.assert_array_equal(
                result["interval"][..., side], result["delta"]
            )

    def test_language_seed_and_signed_delta(self):
        pred, target, status = _toy()
        part = np.arange(256) // 4 % 2 == 1
        pred[1, 2, 0, part] = (target[part] + 1) % 8
        result = self._both(pred, target, status)
        self.assertEqual(result["bySeed"].shape, (2, 3, 3, 3))
        self.assertEqual(result["byLanguage"].shape, (2, 2, 3, 3))
        np.testing.assert_array_equal(result["bySeed"][1, 2, :, 0], 0.5)
        np.testing.assert_array_equal(result["byLanguage"][1, 0, :, 0], 1)
        np.testing.assert_allclose(result["byLanguage"][1, 1, :, 0], 2 / 3)
        np.testing.assert_allclose(result["delta"][1], -1 / 6)
        np.testing.assert_array_equal(result["rate"][0], 1)

    def test_crossed_intervals(self):
        pred, target, status = _toy()
        pred[:, :, 1, : 8 * 9, :13] = (target[: 8 * 9, :13] + 1) % 8
        result = self._both(pred, target, status)
        draws = np.random.default_rng(865703).integers(32, size=(4096, 2, 32))
        fractions = (draws[:, 0] < 9).mean(axis=-1) * (draws[:, 1] < 13).mean(axis=-1)
        want = np.quantile(fractions, [0.025, 0.975])
        np.testing.assert_array_equal(result["interval"][0, 1, 0], want)
        np.testing.assert_array_equal(result["interval"][1, 2, 0], want)
        np.testing.assert_array_equal(result["delta"][:, :, 0], (9 * 13) / 1024)

    def test_account_specific_state_permutations(self):
        pred, target, status = _toy()
        rng = np.random.default_rng(15)
        pred = (pred + rng.integers(2, size=pred.shape)) % 8
        result = self._both(pred, target, status)
        ix = np.stack([rng.permutation(4) for _ in range(32)])
        ix0 = np.arange(32)[:, None]
        shuffled = grade(pred[..., ix0, ix], target[..., ix0, ix], status[ix0, ix])
        for k in ("rate", "delta", "bySeed", "byLanguage", "interval"):
            np.testing.assert_array_equal(shuffled[k], result[k])

    def test_reject_bad_panels(self):
        p, y, s = _toy()
        duplicate = s.copy()
        duplicate[0, 0] = duplicate[0, 1]
        bad = s.copy()
        bad[5, 2, 0] = 2
        for args in (
            (p[:, :, :1], y, s),
            (p.astype(float), y, s),
            (p, y + 8, s),
            (p, y, duplicate),
            (p, y, bad),
            (p, y, s[:1]),
        ):
            for fn in (grade, recount):
                with self.assertRaises(ValueError):
                    fn(*args)
