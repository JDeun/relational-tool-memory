"""Synthetic bilingual panels for the rule-selection statistics replay."""

import unittest

import numpy as np
from rtm_repair_memotwintext_check import check


def _panel():
    group = np.arange(128) // 8
    near = np.arange(128) % 8 < 2
    success = np.zeros((128, 13), bool)
    success[:, :2] = True
    success[:, 2] = near
    success[:, 3] = ~near
    success[:, 4] = group < 8
    success[:, 5] = group >= 8
    success[:, 7] = group % 8 < 4
    success[:, 12] = group % 8 >= 4
    return success, group, near


def _reference(success, group, near):
    def gap(n):
        rivals = np.column_stack((n[:, 1:7], n[:, 7:].max(axis=1)))
        return (n[:, :1] - rivals) / 128

    draws = np.random.default_rng(833204).integers(8, size=(4096, 8))
    weights = (draws[:, :, None] == np.arange(8)).sum(axis=1)
    counts = success.sum(axis=0)
    sampled = weights[:, group % 8] @ success
    delta = gap(counts[None])[0]
    interval = np.quantile(gap(sampled), [0.025, 0.975], axis=0).T
    good = [d >= 0.02 and lo > 0 for d, (lo, _) in zip(delta, interval, strict=True)]
    improved = all(good[j - 1] for j in (2, 3, 4, 5))
    return {
        "counts": counts,
        "nearCounts": np.stack((near, ~near)).astype(int) @ success,
        "delta": delta,
        "interval": interval,
        "improved": improved,
        "internal": improved and good[5] and good[6],
    }


class TwinTextCheckTest(unittest.TestCase):
    def test_paired_draws_and_reselected_reference(self):
        args = _panel()
        z = check(*args, _reference(*args))
        np.testing.assert_array_equal(z["nearCounts"][:, 0], [32, 96])
        np.testing.assert_array_equal(z["nearCounts"][:, 2], [32, 0])
        np.testing.assert_array_equal(z["delta"], [0, 0.75, 0.25, 0.5, 0.5, 1, 0.5])
        np.testing.assert_array_equal(z["interval"][3:5], np.full((2, 2), 0.5))
        first = np.random.default_rng(833204).integers(8, size=(4096, 8))
        copies = (first < 4).sum(1)
        expected = np.minimum(copies, 8 - copies) / 8
        np.testing.assert_array_equal(
            z["interval"][6], np.percentile(expected, [2.5, 97.5])
        )
        self.assertTrue(z["improved"])
        self.assertTrue(z["internal"])

    def test_gates_and_zero_lower_endpoint(self):
        for rival in range(1, 13):
            args = _panel()
            args[0][:, rival] = True
            z = check(*args, _reference(*args))
            self.assertEqual(bool(z["improved"]), rival not in (2, 3, 4, 5))
            self.assertEqual(bool(z["internal"]), rival == 1)
        args = _panel()
        args[0][:, 2] = args[1] % 8 != 0
        z = check(*args, _reference(*args))
        self.assertGreater(z["delta"][1], 0.02)
        self.assertEqual(z["interval"][1, 0], 0)
        self.assertFalse(z["improved"])

    def test_shuffled_requests_and_altered_scores(self):
        rng = np.random.default_rng(3952)
        _, group, near = _panel()
        order = rng.permutation(128)
        args = (rng.random((128, 13)) < 0.55, group[order], near[order])
        z = _reference(*args)
        check(*args, z)
        for key, value in z.items():
            with self.subTest(key=key):
                altered = np.array(value)
                if altered.dtype.kind == "b":
                    altered = ~altered
                else:
                    altered.flat[-1] += 1
                with self.assertRaises(AssertionError):
                    check(*args, {**z, key: altered})

    def test_bad_group_or_nearest_balance(self):
        success, group, near = _panel()
        invalid = near.copy()
        invalid[[0, 11]] = ~invalid[[0, 11]]
        for args in (
            (success.astype(int), group, near),
            (success, group % 8, near),
            (success, group, invalid),
            (success, group, near.astype(int)),
        ):
            with self.assertRaises(ValueError):
                check(*args, {})
