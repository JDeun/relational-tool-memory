"""Shuffled wording families, per-state diagnostics and paired resampling."""

import unittest

import numpy as np
from rtm_repair_memofollow_metrics import metrics


def fixture():
    rng = np.random.default_rng(487)
    group, kind = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    actions = np.broadcast_to(1 - target[None, ..., None], (2, 128, 8, 11)).copy()
    actions[..., 0] = actions[..., 7] = target
    actions[..., 1][:, group < 8] = target[group < 8]
    actions[..., 2][:, kind >= 6] = target[kind >= 6]
    actions[..., 3][:, kind < 2] = target[kind < 2]
    actions[..., 6] = target ^ np.isin(kind, (2, 3, 6, 7))[:, None]
    # The extreme direct columns win on opposite halves of each language.
    even = group % 2 == 0
    actions[..., 8][:, even] = target[even]
    actions[..., 10][:, ~even] = target[~even]
    return actions, target, group, kind, np.ones(2, bool), np.ones(2, bool)


class TestFollowMetrics(unittest.TestCase):
    def test_family_stratification_and_reselection(self):
        args = fixture()
        z = metrics(*args)
        self.assertEqual(z["wins"].shape, (2, 128, 11))
        self.assertEqual(z["wins"].dtype, np.bool_)
        np.testing.assert_array_equal(z["wins"][1, :, 1], args[2] < 8)
        np.testing.assert_array_equal(z["language"][0, :, 1], [64, 0])
        np.testing.assert_array_equal(z["byKind"][1, :, 3], [16, 16, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(z["byKind"][0, :, 8], 8)
        np.testing.assert_array_equal(z["delta"], [[0.5, 0.75, 0.75, 0.5]] * 2)
        np.testing.assert_array_equal(z["interval"][:, 0], 0.5)
        draw = np.random.default_rng(816704).integers(8, size=(4096, 2, 8))
        odd = (draw % 2).mean((1, 2))
        band = np.percentile(np.minimum(odd, 1 - odd), [2.5, 97.5])
        np.testing.assert_array_equal(z["interval"][:, 3], np.stack((band, band)))
        np.testing.assert_array_equal(z["improved"], True)
        np.testing.assert_array_equal(z["internal"], True)
        np.testing.assert_array_equal(z["gateRates"], 1.0)

    def test_single_state_errors_and_gate_rates(self):
        args = fixture()
        actions, _, group, kind = args[:4]
        row = np.flatnonzero((group == 13) & (kind == 2))[0]
        actions[0, row, 1, 0] ^= 1
        actions[1, kind == 4, :, 6] ^= 1
        z = metrics(*args)
        np.testing.assert_array_equal(z["counts"][:, 0], [127, 128])
        np.testing.assert_array_equal(z["accuracy"][:, 0], [1023 / 1024, 1])
        np.testing.assert_array_equal(z["language"][0, :, 0], [64, 63])
        self.assertEqual(z["byKind"][0, 2, 0], 15)
        np.testing.assert_array_equal(z["gateRates"], [[511 / 512, 1], [1, 0.75]])
        # Corruption rates are diagnostic and do not enter the gates.
        np.testing.assert_array_equal(z["internal"], True)

    def test_primary_and_distinctive_criteria(self):
        args = fixture()
        actions, target, group = args[:3]
        # Eight extra perfect sentences confined to a single family give
        # a zero lower bound. The other model ties its joint ablation.
        actions[0, :, :, 1] = target
        actions[0, group == 10, :, 1] ^= 1
        actions[1, :, :, 4] = target
        z = metrics(*args)
        self.assertEqual(z["delta"][0, 0], 8 / 128)
        self.assertEqual(z["interval"][0, 0, 0], 0.0)
        np.testing.assert_array_equal(z["improved"], [False, True])
        np.testing.assert_array_equal(z["internal"], False)
        actions[1, 0, 0, 4] ^= 1
        np.testing.assert_array_equal(metrics(*args)["internal"], [False, True])
        args = fixture()
        args[4][0] = False
        args[5][1] = False
        np.testing.assert_array_equal(metrics(*args)["improved"], False)

    def test_thresholds_and_method_width(self):
        args = fixture()
        actions, target, _, kind = args[:4]
        actions[0, kind >= 4, :, 0] ^= 1
        actions[1, kind >= 4, :, 0] ^= 1
        actions[1, np.flatnonzero(kind == 0)[0], 0, 0] ^= 1
        actions[:, :, :, [1, 3]] = 1 - target[None, ..., None]
        z = metrics(actions[..., :10], *args[1:])
        np.testing.assert_array_equal(z["counts"][:, 0], [64, 63])
        np.testing.assert_array_equal(z["improved"], [True, False])
        np.testing.assert_array_equal(z["internal"], False)

    def test_reject_bad_layout(self):
        args = fixture()
        with self.assertRaises(ValueError):
            metrics(args[0][..., :9], *args[1:])
        for i in range(6):
            invalid = list(fixture())
            if i < 2:
                invalid[i].flat[0] = 2
            elif i < 4:
                invalid[i][0] ^= 1
            else:
                invalid[i] = invalid[i].astype(int)
            with self.subTest(i=i), self.assertRaises(ValueError):
                metrics(*invalid)
