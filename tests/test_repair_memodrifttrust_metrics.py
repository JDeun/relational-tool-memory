"""Synthetic panel controls for adapting to reversed reliability labels."""

import unittest

import numpy as np
from rtm_repair_memodrifttrust_metrics import evaluate


def fixture():
    target = np.tile([[6, 6], [6, 7], [7, 6], [7, 7]], (32, 1, 1))
    target[1::2] = 13 - target[1::2]
    truth = np.zeros((2, 128, 24), int)
    reverse = truth.copy()
    reverse[1, :, 12:] = 1
    paths = np.zeros((*truth.shape, 7), int)
    paths[0, ..., 0] = 1
    paths[1, ::4, 0, 2] = 1
    paths[1, ::4, :2, 5] = 2
    paths[1, ::4, :3, 4] = 1
    h = {
        "paths": paths,
        "obs": np.zeros_like(truth),
        "belief": np.full((*truth.shape, 3), 0.5),
    }
    amount = np.broadcast_to(13 - target[None, ..., None], (2, 32, 4, 2, 19)).copy()
    amount[..., 0] = target
    for model, lengths in enumerate(((6, 7, 9), (10, 5, 11))):
        for (a, b), n in zip(((9, 18), (1, 5), (2, 6)), lengths, strict=True):
            amount[model, n:, :, :, a] = target[n:]
            amount[model, :-n, :, :, b] = target[:-n]
    return target, amount, truth, reverse, h


class TrustMetrics(unittest.TestCase):
    def test_switch_panel_and_resampled_best_methods(self):
        z = evaluate(*fixture())
        for name, shape in (
            ("state", (2, 7)),
            ("rate", (2, 2, 19)),
            ("delta", (9,)),
            ("interval", (9, 2)),
            ("interpret", (2, 2, 3)),
        ):
            self.assertEqual(z[name].shape, shape)
            self.assertEqual(z[name].dtype, np.float64)
        np.testing.assert_array_equal(z["state"][0], [0, 1, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(
            z["state"][1], np.array([96, 96, 95, 96, 93, 94, 96]) / 96
        )
        np.testing.assert_array_equal(z["rate"][:, :, 0], [[0, 0], [1, 1]])
        lengths = (6, 7, 9, 10, 5, 11)
        np.testing.assert_array_equal(z["delta"][:3], np.array([1, 2, 3]) / 96)
        np.testing.assert_array_equal(z["delta"][3:], np.array(lengths) / 32)
        draw = np.random.default_rng(811602).integers(32, size=(4096, 32))
        for i, n in enumerate(lengths, 3):
            missed = np.minimum((draw < n).sum(1), (draw >= 32 - n).sum(1))
            np.testing.assert_array_equal(
                z["interval"][i], np.percentile(missed / 32, [2.5, 97.5])
            )
        self.assertTrue(z["improved"])
        np.testing.assert_array_equal(z["internal"], [True, True])

    def test_rejection_and_return_two_ticks_later(self):
        target, amount, truth, reverse, h = fixture()
        h["paths"][..., 0] = 0
        # Refuse at seven ticks. Two have no later observation of this
        # service. Of the other five only ticks two and three lead to reuse.
        h["obs"][0, 0, [0, 2, 3, 20, 21, 22, 23]] = 1
        # Correctly rejecting the observed bit does not require both bits right.
        h["paths"][0, 0, 0, 0] = 1
        h["paths"][0, 0, 3, 0] = 2
        # In this panel the high and low bit are both incorrectly rejected.
        h["paths"][1, 0, 0, 0] = 2
        h["paths"][1, 0, 1, 0] = 1
        z = evaluate(target, amount, truth, reverse, h)
        self.assertEqual(z["ignore"].dtype, np.int64)
        np.testing.assert_array_equal(z["ignore"], [[7, 7, 5, 2], [2, 0, 2, 2]])

    def test_interpretation_ties_and_switch_point(self):
        target, amount, truth, reverse, h = fixture()
        h["belief"][...] = [0.5, 0.5 + 1e-12, 0.5 + 2e-12]
        h["belief"][1, 0, 12, 0] = 1
        z = evaluate(target, amount, truth, reverse, h)
        expected = np.array([[[1, 1, 0], [1, 1, 0]], [[1, 1, 0], [1 / 1536, 0, 1]]])
        np.testing.assert_array_equal(z["interpret"], expected)

    def test_independent_trajectory_replay(self):
        target, amount, truth, reverse, h = fixture()
        i, j, k = np.indices(truth.shape)
        truth[:] = (j + 2 * i + k // 3) % 4
        h["paths"][..., 0] = (k // 5 + i + j) % 4
        amount[1, ::3, :, 0, 0] = 13 - amount[1, ::3, :, 0, 0]
        z = evaluate(target, amount, truth, reverse, h)
        for panel in range(2):
            hit = np.zeros((2, 19), int)
            for stream in range(128):
                group = stream // 4
                state = h["paths"][panel, stream, :, 0]
                chosen = amount[:, group][:, state]
                label = target[group, truth[panel, stream]]
                hit += (chosen == label[None, :, :, None]).all(axis=2).sum(1)
            np.testing.assert_array_equal(z["rate"][panel], hit / 3072)

    def test_thresholds_and_cluster_lower_bounds(self):
        for arm in (2, 5, 4):
            target, amount, truth, reverse, h = fixture()
            h["paths"][1, :, :, arm] = 0
            h["paths"][1, :4, :, arm] = 1
            z = evaluate(target, amount, truth, reverse, h)
            self.assertGreater(z["delta"][:3].min(), 0.01)
            self.assertEqual(z["interval"][:3, 0].min(), 0)
            self.assertFalse(z["improved"])
            np.testing.assert_array_equal(z["internal"], False)
        target, amount, truth, reverse, h = fixture()
        h["paths"][1, 0:8, 0, 2] = 0
        self.assertFalse(evaluate(target, amount, truth, reverse, h)["improved"])
        for arm in (1, 2, 5, 6, 9, 13, 18):
            target, amount, truth, reverse, h = fixture()
            amount[1, ..., arm] = target
            np.testing.assert_array_equal(
                evaluate(target, amount, truth, reverse, h)["internal"], [True, False]
            )

    def test_bad_inputs(self):
        for field, bad in (
            ("paths", 4),
            ("obs", -1),
            ("belief", 1.01),
            ("belief", np.nan),
        ):
            args = fixture()
            args[-1][field].flat[0] = bad
            with self.assertRaises(ValueError):
                evaluate(*args)
        for index in range(4):
            args = list(fixture())
            args[index] = args[index][:-1]
            with self.assertRaises(ValueError):
                evaluate(*args)
