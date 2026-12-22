"""Synthetic archive checks for strict sentence gates and intervention rates."""

import unittest

import numpy as np
from rtm_repair_memofollow_check import check
from rtm_repair_memofollow_metrics import metrics


def fixture():
    rng = np.random.default_rng(839)
    group, kind = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    actions = np.repeat(target[None, :, :, None], 2, axis=0)
    actions = np.repeat(actions, 12, axis=3)
    # One incorrect situation loses the sentence. Direct 8 and 11 win on
    # complementary provider subsets, independently within each language.
    actions[:, :, 0, 1:6] ^= 1
    actions[:, :, 0, 8:] ^= 1
    left = group % 8 < 4
    actions[:, left, 0, 8] ^= 1
    actions[:, ~left, 0, 11] ^= 1
    actions[:, np.isin(kind, (2, 3, 6, 7)), :, 6] ^= 1
    return actions, target, group, kind, np.ones(2, bool), np.ones(2, bool)


class FollowAuditTest(unittest.TestCase):
    def test_reselection_and_language_groups(self):
        args = fixture()
        z = metrics(*args)
        out = check(*args, z)
        self.assertEqual(
            set(out), {"counts", "delta", "interval", "improved", "internal"}
        )
        np.testing.assert_array_equal(
            out["counts"][:, [0, 1, 8, 11]], [[128, 0, 64, 64]] * 2
        )
        np.testing.assert_array_equal(z["accuracy"][:, 1], 7 / 8)
        np.testing.assert_array_equal(z["gateRates"], 1)
        np.testing.assert_array_equal(out["internal"], True)
        draws = np.random.default_rng(816704).integers(8, size=(4096, 2, 8))
        left = (draws < 4).mean(axis=(1, 2))
        ci = np.quantile(np.minimum(left, 1 - left), [0.025, 0.975])
        np.testing.assert_array_equal(out["interval"][:, 3], np.tile(ci, (2, 1)))

    def test_strict_thresholds_and_rates_on_original_mistakes(self):
        args = fixture()
        a, target, group, kind = args[:4]
        rank = kind * 16 + group
        for arm, n in enumerate((64, 56, 60, 56, 63, 63, 0, 64, 60, 0, 0, 0)):
            a[..., arm] = target
            a[:, rank >= n, 0, arm] ^= 1
        a[..., 6] = a[..., 0]
        a[:, np.isin(kind, (0, 1, 4, 5)), :, 6] ^= 1
        z = metrics(*args)
        np.testing.assert_array_equal(z["gateRates"], 0)
        np.testing.assert_array_equal(check(*args, z)["internal"], True)
        # A tie with an ablation blocks internal credit only. A seven-sentence
        # margin over the quantity-only arm blocks the primary criterion.
        a[0, rank == 63, 0, 4] ^= 1
        a[1, rank == 56, 0, 1] ^= 1
        out = check(*args, metrics(*args))
        np.testing.assert_array_equal(out["improved"], [True, False])
        np.testing.assert_array_equal(out["internal"], False)

    def test_interval_floor_and_preservation_flags(self):
        args = fixture()
        a, target, group = args[:3]
        a[..., 1] = target
        a[:, group == 0, 0, 1] ^= 1
        out = check(*args, metrics(*args))
        np.testing.assert_array_equal(out["delta"][:, 0], 8 / 128)
        np.testing.assert_array_equal(out["interval"][:, 0, 0], 0)
        np.testing.assert_array_equal(out["improved"], False)
        args = fixture()
        args[4][0] = False
        args[5][1] = False
        np.testing.assert_array_equal(check(*args, metrics(*args))["improved"], False)

    def test_archive_tampering(self):
        args = fixture()
        z = metrics(*args)
        for name, x in z.items():
            bad = x.copy()
            bad.flat[0] = int(not x.flat[0])
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                check(*args, {**z, name: bad})
        with self.assertRaises(AssertionError):
            check(*args, {**z, "counts": z["counts"].astype(np.float64)})

    def test_incomplete_family(self):
        args = fixture()
        z = metrics(*args)
        args[2][0], args[3][0] = args[2][1], args[3][1]
        with self.assertRaisesRegex(ValueError, "per group"):
            check(*args, z)
