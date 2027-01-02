"""Synthetic comparisons of old weights, new coefficients and direct controls."""

import unittest

import numpy as np
from rtm_repair_memofollowblock_metrics import metrics


def fixture():
    rng = np.random.default_rng(934)
    group, kind = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    actions = np.broadcast_to(1 - target[None, ..., None], (2, 128, 8, 23)).copy()
    actions[..., 0] = actions[..., 7] = actions[..., 10] = target
    actions[..., 6] = target ^ np.isin(kind, (2, 3, 6, 7))[:, None]
    for arm, rows in (
        (1, group < 8),
        (2, kind == 2),
        (3, kind < 2),
        (8, kind != 3),
        (9, kind >= 4),
        (11, group % 2 == 0),
        (22, group % 2 == 1),
    ):
        actions[..., arm][:, rows] = target[rows]
    return actions, target, group, kind, np.ones(2, bool), np.ones(2, bool)


class TestBlockMetrics(unittest.TestCase):
    def test_paired_reselection_and_stratification(self):
        args = fixture()
        z = metrics(*args)
        self.assertEqual(z["wins"].shape, (2, 128, 23))
        np.testing.assert_array_equal(z["wins"][1, :, 1], args[2] < 8)
        np.testing.assert_array_equal(z["language"][0, :, 1], [64, 0])
        np.testing.assert_array_equal(z["single"], z["byKind"][:, 2:6].sum(1))
        np.testing.assert_array_equal(z["byKind"][1, :, 3], [16, 16, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(z["delta"], [[0.25, 0.5, 0.5, 1, 0.75, 0.5]] * 2)
        np.testing.assert_array_equal(z["interval"][:, 2], 0.5)
        draw = np.random.default_rng(818204).integers(8, size=(4096, 2, 8))
        odd = (draw % 2).mean((1, 2))
        band = np.percentile(np.minimum(odd, 1 - odd), [2.5, 97.5])
        np.testing.assert_array_equal(z["interval"][:, -1], [band, band])
        for name in ("improved", "internal", "refit"):
            np.testing.assert_array_equal(z[name], True)
        np.testing.assert_array_equal(z["gateRates"], 1)

    def test_single_service_and_total_gates(self):
        args = fixture()
        actions, target, group, kind = args[:4]
        actions[:] = 1 - target[None, ..., None]
        slot = (kind == 2) | (kind == 3)
        old = (kind == 2) | ((kind == 3) & (group < 8)) | ((kind == 0) & (group < 8))
        actions[..., 0][:, slot] = target[slot]
        actions[..., 8][:, old] = target[old]
        actions[1, np.flatnonzero(kind == 7)[0], :, 8] = target[kind == 7][0]
        z = metrics(*args)
        np.testing.assert_array_equal(z["single"][:, 0], 32)
        np.testing.assert_array_equal(z["counts"][:, 8], [32, 33])
        np.testing.assert_array_equal(z["delta"][:, 0], 8 / 64)
        np.testing.assert_array_equal(z["improved"], [True, False])
        np.testing.assert_array_equal(z["internal"], [True, False])
        np.testing.assert_array_equal(z["refit"], True)
        # Fail the absolute threshold even with a large gain and no total loss.
        actions[:, :, :, 8] = 1 - target
        actions[0, np.flatnonzero(slot)[0], 0, 0] ^= 1
        np.testing.assert_array_equal(metrics(*args)["improved"], [False, True])

    def test_refit_is_independent_and_requires_positive_lower_bound(self):
        args = fixture()
        actions, target, group, kind = args[:4]
        actions[..., 9] = target
        actions[0, group == 0, :, 9] ^= 1
        actions[1, (group < 4) & (kind == 3), :, 9] ^= 1
        z = metrics(*args)
        np.testing.assert_array_equal(z["delta"][:, 1], 4 / 64)
        self.assertEqual(z["interval"][0, 1, 0], 0)
        np.testing.assert_array_equal(z["refit"], [False, True])
        np.testing.assert_array_equal(z["internal"], True)
        args[4][0] = False
        args[5][1] = False
        z = metrics(*args)
        np.testing.assert_array_equal(z["improved"], False)
        np.testing.assert_array_equal(z["refit"], [False, True])
        np.testing.assert_array_equal(z["internal"], False)

    def test_ablation_and_single_state_errors(self):
        args = fixture()
        actions, target, group, kind = args[:4]
        actions[0, :, :, 4] = target
        actions[1, :, :, 5] = target
        actions[:, kind == 7, :, 4:6] = 1 - target[None, kind == 7, :, None]
        np.testing.assert_array_equal(metrics(*args)["internal"], False)
        chosen = (group == 9) & (kind == 4)
        actions[0, chosen, 0, 4] ^= 1
        actions[1, chosen, 0, 6] ^= 1
        z = metrics(*args)
        np.testing.assert_array_equal(z["internal"], [True, False])
        self.assertEqual(z["accuracy"][0, 4], (7 * 128 - 1) / 1024)
        np.testing.assert_array_equal(z["gateRates"], [[1, 1], [1, 511 / 512]])

    def test_wrong_width_or_duplicate_condition(self):
        args = fixture()
        with self.assertRaises(ValueError):
            metrics(args[0][..., :22], *args[1:])
        args[3][0] ^= 1
        with self.assertRaises(ValueError):
            metrics(*args)
