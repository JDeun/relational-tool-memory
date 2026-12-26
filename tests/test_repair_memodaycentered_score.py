"""Synthetic cross-domain polarity, ordering and paired threshold checks."""

import unittest

import numpy as np
import rtm_repair_memodaycentered_score as score
from rtm_repair_memodaycentered_policy import calibrate


def fixture():
    reports = np.tile([[0, 0], [1, 0], [0, 1], [1, 1]], (64, 1, 1))
    p = np.arange(64)
    source = p % 2
    truth = {
        "source": source,
        "truth": reports,
        "target": reports[p, :, source],
    }
    margins = np.ones(score.SHAPE)
    margins[:, :, 2] += 2 * reports.transpose(0, 2, 1)
    margins[:, :, 6, 0] = 3 - 2 * reports[..., 0]
    return margins, source.copy(), truth


def run(margins, choice, truth):
    raw = {"margins": margins, "pred": (margins > 0).astype(np.int64)}
    return score.summarize(raw, calibrate(margins), choice, truth)


class CenteredTests(unittest.TestCase):
    def test_positivity_constant_and_paired_calibration(self):
        result = run(*fixture())
        eq = np.testing.assert_array_equal
        eq(result["hits"][0, :, 2], [128, 256])
        eq(result["yes"][0, :, 2], [256, 128])
        eq(result["fidelity"], result["hits"])
        eq(result["constant"][0, :, 2], [64, 0])
        eq(result["changed"][0, :, 2], [0, 128])
        eq(result["delta"], 0.5)
        eq(result["ci"], 0.5)
        eq(result["passed"], True)
        eq(result["unique"], True)

    def test_ordering_ties_and_reversed_polarity(self):
        margins, choice, truth = fixture()
        # A positives have scores 2 and 1 against two negatives at 1.
        margins[:, :, 5, 0, 1] = 2
        result = run(margins, choice, truth)
        eq = np.testing.assert_array_equal
        eq(result["ordering"][0, 2], [1, 1])
        eq(result["ordering"][1, 5], [0.75, 0.5])
        eq(result["ordering"][1, 6], [0.0, 0.5])
        eq(result["pairRate"][:, 5], 0.625)
        eq(result["pairRate"][:, 6], 0.25)

    def test_actual_source_and_selected_source(self):
        margins, choice, truth = fixture()
        choice[:17] ^= 1
        result = run(margins, choice, truth)
        self.assertEqual(result["hits"][0, 1, 2], 222)
        self.assertEqual(result["fidelity"][0, 1, 2], 256)
        self.assertEqual(result["changed"][0, 1, 2], 128)

    def test_eight_gains_and_accuracy_boundary(self):
        margins, choice, truth = fixture()
        margins[:, :, 2] = 1
        for i, n in enumerate((13, 12)):
            margins[i, :n, 2, :, 3] = 2
            margins[i, : n - 8, 2, :, 0] = -1
        result = run(margins, choice, truth)
        np.testing.assert_array_equal(result["hits"][:, 1, 2], [141, 140])
        np.testing.assert_array_equal(result["delta"][:, 0], 8 / 256)
        np.testing.assert_array_equal(result["passed"], [True, False])
        np.testing.assert_array_equal(result["unique"], True)
        margins[0, 5, 2, :, 0] = -1
        result = run(margins, choice, truth)
        self.assertEqual(result["delta"][0, 0], 7 / 256)
        self.assertFalse(result["passed"][0])

    def test_confidence_and_unique_gates(self):
        margins, choice, truth = fixture()
        # Raw and centered answers already agree outside two question families.
        margins[:, 4:, 2] = np.where(margins[:, 4:, 2] == 1, -1, 3)
        result = run(margins, choice, truth)
        np.testing.assert_array_equal(result["delta"][:, 0], 8 / 256)
        np.testing.assert_array_equal(result["ci"][:, 0, 0], 0)
        np.testing.assert_array_equal(result["passed"], False)
        margins, choice, truth = fixture()
        margins[:, :, 3] = margins[:, :, 2]
        margins[0, :12:2, 3, :, 3] = 1
        margins[1, :10:2, 3, :, 3] = 1
        result = run(margins, choice, truth)
        np.testing.assert_array_equal(result["delta"][:, 3] * 256, [6, 5])
        np.testing.assert_array_equal(result["unique"], [True, False])

    def test_unbalanced_source_and_nonfinite_margins(self):
        margins, choice, truth = fixture()
        truth["truth"][0, 3, 1] = 0
        with self.assertRaises(ValueError):
            run(margins, choice, truth)
        margins, choice, truth = fixture()
        adjusted = calibrate(margins)
        margins[1, 1, 1, 1, 1] = np.nan
        raw = {"margins": margins, "pred": (margins > 0).astype(np.int64)}
        with self.assertRaises(ValueError):
            score.summarize(raw, adjusted, choice, truth)


if __name__ == "__main__":
    unittest.main()
