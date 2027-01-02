"""Synthetic world-level tests for first-request allocation and editing."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayimpact_score as score

eq = np.testing.assert_array_equal


class ImpactTest(unittest.TestCase):
    def setUp(self):
        policy = np.arange(64)
        reports = np.tile([[0, 1], [0, 0], [1, 0], [1, 1]], (64, 1, 1))
        source = np.tile(policy % 2, (128, 1))
        target = reports[policy, :, source]
        self.truth = {"source": source, "target": target, "truth": reports}
        groups = np.array(
            [np.where((policy - i) % 8 < 3, 0, 1 + policy % 2) for i in range(4)]
        )
        self.ep = {
            "seeds": np.arange(128),
            "choice": np.tile(source[None, :, None], (2, 1, 4, 1)),
            "group": np.tile(groups, (2, 128, 1, 1)),
        }
        self.pred = np.tile(reports.transpose(2, 0, 1), (2, 3, 3, 1, 1, 1))
        # Policy 3 is checked under first allocation but not history.
        self.pred[:, 0, 1:, :, 3, 0] ^= 1
        self.pred[:, 1:, :, :, 11:15, 2] ^= 1

    def result(self):
        return score.summarize(self.ep, {"pred": self.pred}, self.truth)

    def test_report_exact_thresholds_and_allocations(self):
        inputs = {8935: self.ep, 8938: {"pred": self.pred}}
        with (
            patch.object(score.data, "PINS", {i: str(i) for i in range(8934, 8939)}),
            patch.object(score.data, "read", side_effect=inputs.__getitem__),
            patch.object(score.data, "labels", return_value=self.truth) as labels,
        ):
            meta, out = score.report()
        labels.assert_called_once_with(self.ep["seeds"])
        self.assertEqual(meta["run"], 8939)
        self.assertEqual(meta["seed"], 893403)
        self.assertEqual(out["counts"].shape, (2, 128, 4, 3, 3))
        eq(out["sourceHits"], 64)
        eq(out["mean"][0, 0, 0], [63, 192, 255])
        eq(out["mean"][0, 1, 0], [64, 192, 256])
        eq(out["effect"], [[1, 0, 1, 4, 4]] * 2)
        eq(out["ci"][..., 0], out["effect"])
        eq(out["ci"][..., 1], out["effect"])
        eq(out["passed"], True)
        eq(out["edit"], True)

    def test_total_and_individual_controls_are_required(self):
        # The first allocation loses a later answer that history got right.
        self.pred[0, 0, 1:, :, 0, 3] ^= 1
        self.pred[1, 2, :, :, 11, 2] ^= 1
        out = self.result()
        eq(out["effect"], [[1, -1, 0, 3, 3], [1, 0, 1, 4, 3]])
        eq(out["passed"], [False, True])
        eq(out["edit"], False)
        self.pred[0, 1:, :, :, 10, 2] ^= 1
        eq(self.result()["edit"], [True, False])

    def test_resolved_predictions_and_paired_draws(self):
        rng = np.random.default_rng(109)
        self.ep["choice"] = rng.integers(2, size=(2, 128, 4, 64))
        self.pred[:] = rng.integers(2, size=self.pred.shape)
        source = rng.integers(2, size=(128, 64))
        self.truth["source"] = source
        self.truth["target"] = self.truth["truth"][np.arange(64), :, source]
        out = self.result()
        expected = np.empty_like(out["counts"])
        for model, strategy, reader in np.ndindex(2, 4, 3):
            response = np.empty_like(self.truth["target"])
            for group, direction in np.ndindex(3, 2):
                mask = (self.ep["group"][model, :, strategy] == group) & (
                    self.ep["choice"][model, :, strategy] == direction
                )
                response[mask] = self.pred[
                    model, reader, group, direction, np.where(mask)[1]
                ]
            hits = (response == self.truth["target"]).sum(axis=1)
            expected[model, :, strategy, reader] = np.column_stack(
                (hits[:, 0], hits[:, 1:].sum(1), hits.sum(1))
            )
            eq(
                out["sourceHits"][model, :, strategy],
                (self.ep["choice"][model, :, strategy] == source).sum(1),
            )
        eq(out["counts"], expected)
        eq(out["mean"], expected.mean(1))
        draws = np.random.default_rng(893403).integers(128, size=(4096, 128))
        for column, (strategy, reader, part) in enumerate(
            ((0, 0, 0), (0, 0, 1), (0, 0, 2), (1, 1, 2), (1, 2, 2))
        ):
            gain = expected[:, :, 1, 0, part] - expected[:, :, strategy, reader, part]
            ci = np.quantile(gain[:, draws].mean(-1), [0.025, 0.975], axis=1)
            eq(out["effect"][:, column], gain.mean(1))
            eq(out["ci"][:, column], ci.T)

    def test_positive_mean_with_zero_lower_bound_fails(self):
        # Only two worlds gain 64 first answers each, the rest are ties.
        self.pred[:, 0, 1:, :, 3, 0] ^= 1
        self.ep["choice"][:, :2, 0] ^= 1
        out = self.result()
        eq(out["effect"][:, 0], 1)
        eq(out["ci"][:, 0, 0], 0)
        eq(out["passed"], False)
        eq(out["edit"], True)

    def test_bad_selections_and_labels_are_rejected(self):
        self.ep["group"][1, 0, 2, 5] = 3
        with self.assertRaises(ValueError):
            self.result()
        self.ep["group"][1, 0, 2, 5] = 2
        self.truth["target"][1, 2, 3] ^= 1
        with self.assertRaises(AssertionError):
            self.result()
