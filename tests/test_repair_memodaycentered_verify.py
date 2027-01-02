"""Independent threshold and ranking checks on fabricated report margins."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaycentered_policy as policy
import rtm_repair_memodaycentered_score as scoring
import rtm_repair_memodaycentered_verify as verify


def example():
    rng = np.random.default_rng(41)
    p = np.arange(64)
    reports = np.stack([rng.permutation([[0, 0], [0, 1], [1, 0], [1, 1]]) for _ in p])
    source = rng.integers(2, size=64)
    truth = {"source": source, "truth": reports, "target": reports[p, :, source]}
    choice = source ^ (p % 8 == 0)
    margins = np.zeros((2, 64, 8, 2, 4))
    offset = 4 + p // 32 + 10 * (p % 2)
    signal = reports.transpose(0, 2, 1) * 4 - 2
    margins[0, :, 2] = signal + offset[:, None, None]
    margins[1, :, 2] = -signal + offset[:, None, None]
    margins[:, :, 4, 0] = -1
    margins[:, :, 4, 1] = 9
    margins[:, :, 5:] = rng.integers(-3, 6, size=(2, 64, 3, 2, 4))
    raw = {"margins": margins, "pred": (margins > 0).astype(np.int64)}
    return raw, policy.calibrate(margins), choice, truth


class CenteredVerifyTest(unittest.TestCase):
    def setUp(self):
        self.raw, self.adjusted, self.choice, self.truth = example()

    def test_full_replay_and_reject_altered_confidence_interval(self):
        score = scoring.summarize(self.raw, self.adjusted, self.choice, self.truth)
        snapshots = {
            8854: {"choice": self.choice},
            8857: self.raw,
            8870: self.adjusted,
            8871: score,
        }
        with (
            patch.object(verify.data, "read", side_effect=snapshots.__getitem__),
            patch.object(verify.notice, "read", side_effect=snapshots.__getitem__),
            patch.object(verify.data, "PINS", {k: str(k) for k in snapshots}),
            patch.object(verify.notice, "labels", return_value=self.truth),
        ):
            meta, outputs = verify.report()
            self.assertEqual(meta["run"], 8872)
            np.testing.assert_array_equal(outputs["passed"], [True, False])
            np.testing.assert_array_equal(outputs["unique"], [True, False])
            score["ci"][1, 0, 1] -= 1e-4
            with self.assertRaisesRegex(AssertionError, "ci"):
                verify.report()

    def test_no_calibration_from_current_domain_or_source(self):
        verify.thresholds(self.raw, self.adjusted)
        offsets = self.adjusted["median"]
        np.testing.assert_array_equal(offsets[0, :, :, 2], [[5, 15], [4, 14]])
        np.testing.assert_array_equal(offsets[:, :, :, 4], 4)
        offsets[0, 0, :, 2] = offsets[0, 1, :, 2]
        with self.assertRaisesRegex(AssertionError, "cross-domain"):
            verify.thresholds(self.raw, self.adjusted)

    def test_ties_negative_and_pair_ordering_uses_margins(self):
        versions = verify.thresholds(self.raw, self.adjusted)
        row = verify.audit(versions[0], self.raw["margins"][0], self.choice, self.truth)
        np.testing.assert_array_equal(row["ordering"][0], 0.5)
        np.testing.assert_array_equal(row["ordering"][2], 1.0)
        np.testing.assert_array_equal(row["yes"][:, 0], 0)
        np.testing.assert_array_equal(row["yes"][:, 2], [256, 128])
        np.testing.assert_array_equal(row["changed"][:, 2], [0, 128])
        np.testing.assert_array_equal(row["constant"][:, 2], [64, 0])
        self.assertEqual(row["fidelity"][1, 2], 256)
        self.assertEqual(row["hits"][1, 2], 240)

    def test_partial_pair_ties_and_reversed_ordering(self):
        z = self.raw["margins"][1]
        # For source A the four comparisons are a loss, two ties and a win.
        for i, question in enumerate(self.truth["truth"]):
            for polarity in (0, 1):
                z[i, 0, 0, question[:, 0] == polarity] = [-1, 1]
        order = verify.ordering(z, self.truth["truth"])
        self.assertEqual(order[0, 0], 0.5)
        np.testing.assert_array_equal(order[2], 0.0)

    def test_tampered_threshold_decision_or_missing_margin(self):
        self.adjusted["pred"][0, 2, 2, 1, 3] ^= 1
        with self.assertRaisesRegex(AssertionError, "centered decisions"):
            verify.thresholds(self.raw, self.adjusted)
        self.raw["margins"][0, 1, 0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "margins"):
            verify.thresholds(self.raw, self.adjusted)
