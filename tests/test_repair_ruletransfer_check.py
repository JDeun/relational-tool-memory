"""R7368. Controlled transfers with ties and distinct minimax selections."""

import unittest

import numpy as np
from rtm_repair_ruletransfer_check import _choose, verify


def _sample():
    g = np.full((2, 2, 12, 8, 251), 0.3)
    # Method 6 wins on mean in panel zero. Method 7 is more robust, tied
    # with 8. Their roles reverse when selecting on panel one.
    g[0, 0, ..., 3] = 0.81
    g[0, 0, ..., 6] = [0.9] * 7 + [0.6]
    g[0, 0, ..., 7:9] = 0.8
    g[1, 0, ..., 3] = 0.75
    g[1, 0, ..., 6] = [0.9] + [0.7] * 7
    g[1, 0, ..., 7] = 0.75

    # Include both shortlist boundaries and a tie with the internal read.
    # Omitting operation zero removes the entire advantage over method 6.
    g[0, 1, ..., 3] = 0.78
    g[0, 1, ..., 6:8] = 0.76
    g[0, 1, ..., 8] = 0.755
    g[0, 1, ..., 250] = 0.75
    g[1, 1, ..., 3] = 0.8
    g[1, 1, ..., 6] = [0.64] + [0.8] * 7
    g[1, 1, ..., 7] = 0.81
    g[1, 1, ..., 8] = 0.77
    g[1, 1, ..., 250] = 0.8

    choice = np.array([[[6, 7], [6, 6]], [[7, 6], [7, 7]]])
    short = np.zeros((2, 2, 3, 245), bool)
    short[0, 0, :, 0] = True
    short[1, 0, :, 1] = True
    short[0, 1, :, :2] = True
    short[0, 1, 1:, 2] = True
    short[0, 1, 2, -1] = True
    short[1, 1, :, 1] = True
    short[1, 1, 2, -1] = True
    bounds = np.empty((2, 2, 3, 4))
    bounds[0, 0] = (0.725, 0.725, 1, 0)
    bounds[1, 0] = (0.8, 0.8, 1, 0)
    bounds[0, 1] = [(0.78, 0.81, 2, 1), (0.77, 0.81, 3, 1), (0.77, 0.81, 4, 2)]
    bounds[1, 1] = [(0.76, 0.76, 1, 0), (0.76, 0.76, 1, 0), (0.75, 0.76, 2, 0)]
    gaps = np.empty((2, 2, 2, 9))
    for source, model, method in np.ndindex(2, 2, 2):
        target = g[1 - source, model, 0]
        diff = target[:, 3] - target[:, choice[source, model, method]]
        gaps[source, model, method, 0] = diff.mean()
        gaps[source, model, method, 1:] = (diff.sum() - diff) / 7
    passed = np.array([[[True, False], [False, False]], [[True, False], [True, True]]])
    return (
        g,
        {"choice": choice, "short": short},
        {"bounds": bounds, "gap": gaps, "passed": passed},
    )


class RuleTransferCheck(unittest.TestCase):
    def test_two_directions_tied_shortlists_and_leave_one_out(self):
        groups, f, results = _sample()
        self.assertIsNone(verify(groups, f, results))
        # Reversing two environments' scores leaves the per-tool averages fixed.
        groups[0, 0, 0, :, 7] += 0.15
        groups[0, 0, 1, :, 7] -= 0.15
        self.assertIsNone(verify(groups, f, results))

    def test_minimax_ties_use_mean_then_id(self):
        source = np.full((8, 251), 0.25)
        source[:, 6] = [0.85] * 7 + [0.5]
        source[:, 7] = 0.75
        source[:, 8] = [0.75] + [0.77] * 6 + [0.8]
        source[:, 249] = source[:, 8] + 1e-13
        self.assertEqual(_choose(source)[0], (6, 8))
        source[:, 249] += 1e-8
        self.assertEqual(_choose(source)[0], (6, 249))

    def test_detects_corrupted_source_and_target_fields(self):
        groups, f, results = _sample()
        for key in ("choice", "short", "bounds", "passed", "gap"):
            bad = (f if key in f else results)[key].copy()
            if bad.dtype.kind == "b":
                bad.flat[0] = not bad.flat[0]
            else:
                bad.flat[0] += 1
            with self.assertRaises(AssertionError):
                verify(groups, {**f, key: bad}, {**results, key: bad})

    def test_invalid_scores_or_method_count(self):
        groups, f, results = _sample()
        with self.assertRaises(ValueError):
            verify(groups[..., :-1], f, results)
        groups.flat[0] = np.nan
        with self.assertRaises(ValueError):
            verify(groups, f, results)
