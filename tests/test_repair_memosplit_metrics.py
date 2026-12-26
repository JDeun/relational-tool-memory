"""Synthetic checks for the two information sources and unrelated active writes."""

import unittest

import numpy as np
from rtm_repair_memosplit_metrics import interference, metrics


def fixture():
    rng = np.random.default_rng(158)
    group, member = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    keep = np.arange(8) != rng.integers(8, size=(2, 128, 1))
    totals = np.zeros(34, int)
    totals[:9] = [7, 1, 4, 6, 6, 7, 5, 6, 2]
    totals[33] = 3
    wins = member[:, None] < totals
    wins[:, 7] = member >= 2
    wins[:, 10] = member >= 6
    wins[:, 9] = (member < 6) & (group % 2 == 0)
    wins[:, 32] = (member < 6) & (group % 2 == 1)
    actions = np.broadcast_to(target[None, ..., None], (2, 128, 8, 34)).copy()
    for m in (0, 1):
        actions[m, np.arange(128), keep[m].argmax(axis=1)] ^= ~wins
    actions[~keep] ^= 1
    return actions, target, keep, group, np.ones(2, bool), np.ones(2, bool)


class TestSplitMetrics(unittest.TestCase):
    def test_transfer_with_losses_and_reselected_direct(self):
        args = fixture()
        result = metrics(*args)
        self.assertEqual(
            set(result),
            {
                "counts",
                "rows",
                "rescued",
                "lost",
                "disagreed",
                "fixedDirect",
                "harmedDirect",
                "delta",
                "interval",
                "improved",
                "repair",
                "internal",
            },
        )
        np.testing.assert_array_equal(result["counts"][:, 0], 112)
        np.testing.assert_array_equal(result["rows"], result["counts"] + 768)
        np.testing.assert_array_equal(result["delta"] * 8, [[2, 1, 4, 6, 3, 5, 4]] * 2)
        np.testing.assert_array_equal(result["lost"], 16)
        np.testing.assert_array_equal(result["rescued"], 32)
        np.testing.assert_array_equal(result["disagreed"], 112)
        np.testing.assert_array_equal(result["fixedDirect"], 96)
        np.testing.assert_array_equal(result["harmedDirect"], 16)
        draw = np.random.default_rng(821504).integers(8, size=(4096, 2, 8))
        share = (draw % 2).mean(axis=(1, 2))
        best = 0.75 * np.maximum(share, 1 - share)
        band = np.percentile(0.875 - best, [2.5, 97.5])
        np.testing.assert_array_equal(result["interval"][:, -1], [band, band])
        for key in ("improved", "repair", "internal"):
            np.testing.assert_array_equal(result[key], True)
        args[0][~args[2]] ^= 1
        repeated = metrics(*args)
        for key in result:
            np.testing.assert_array_equal(repeated[key], result[key])

    def test_require_both_sources_and_lower_bounds(self):
        args = fixture()
        actions, _, _, group, _, _ = args
        # Both models gain eight sentences, but only one gain spans families.
        for m, arm in ((0, 6), (1, 7)):
            actions[m, :, :, arm] = actions[m, :, :, 0]
            for g in range(8 if m == 0 else 2):
                idx = np.flatnonzero(group == g)
                before = actions[m, idx, :, 0] == args[1][idx]
                rows = idx[(before & args[2][m, idx]).sum(1) == 7]
                actions[m, rows[: 1 if m == 0 else 4], :, arm] ^= 1
        z = metrics(*args)
        np.testing.assert_array_equal(z["delta"][[0, 1], [0, 1]], 8 / 128)
        np.testing.assert_array_equal(z["interval"][0, 0], 8 / 128)
        self.assertEqual(z["interval"][1, 1, 0], 0)
        np.testing.assert_array_equal(z["improved"], [True, False])
        np.testing.assert_array_equal(z["repair"], True)
        np.testing.assert_array_equal(z["internal"], [True, False])

    def test_ablation_and_disabled_preservation(self):
        args = fixture()
        for m, arm in enumerate((3, 4)):
            args[0][m, ..., arm] = args[0][m, ..., 0]
        result = metrics(*args)
        np.testing.assert_array_equal(result["internal"], False)
        np.testing.assert_array_equal(result["repair"], True)
        args[4][0] = args[5][1] = False
        result = metrics(*args)
        np.testing.assert_array_equal(result["repair"], False)
        np.testing.assert_array_equal(result["improved"], True)

    def test_interference_boundary(self):
        top = np.zeros((2, 120, 2), dtype=np.int64)
        top[:, 0, 1] = 13
        top[1, 1, 0] = 9
        kl = np.full((2, 120), 0.01)
        result = interference(top, kl)
        self.assertEqual(set(result), {"generalChanges", "generalKL", "preserved"})
        np.testing.assert_array_equal(result["generalChanges"], [1, 2])
        np.testing.assert_array_equal(result["generalKL"], 0.01)
        np.testing.assert_array_equal(result["preserved"], [True, False])
        top[:] = 4
        kl = np.zeros((2, 120), np.float32)
        kl[:, 0] = [1.21, 1.19]
        result = interference(top, kl)
        self.assertEqual(result["generalKL"].dtype, np.float64)
        np.testing.assert_array_equal(result["generalKL"], kl[:, 0].astype(float) / 120)
        np.testing.assert_array_equal(result["preserved"], [False, True])

    def test_interference_invalid(self):
        top = np.zeros((2, 120, 2), dtype=np.int64)
        kl = np.zeros((2, 120))
        for t, values in (
            (top - 1, kl),
            (top.astype(float), kl),
            (top[:, :119], kl),
            (top, kl.astype(int)),
            (top, kl - 1),
            (top, kl + np.nan),
            (top, kl + np.inf),
            (top, kl[:, 0]),
        ):
            with self.assertRaises(ValueError):
                interference(t, values)
