"""Synthetic policy traces for the independent overlap recount."""

import unittest
from itertools import product

from research.evaluations.rtm_overlap_check import _decode, _panel, _replay, _same_bound


def _catalog():
    return [
        {
            "hits": [int(start == i) for start in pair for i in range(7)],
            "labels": [int(1 <= start <= 4) for start in pair],
        }
        for pair in product(range(8), repeat=2)
    ]


def _rows():
    return [[0, w, 0, int(w < 8), 7, int(w % 8 == 0), 0] for w in range(64)]


def _audit(rows, fixed=False):
    return _replay(rows, _decode(_catalog()), {0: [1] * 64}, fixed)


def _fixture():
    names = ("fixed", "oracle", "q06", "external06", "q17", "external17")
    panel = {"rows": {name: _rows() for name in names}}
    panel["rows"]["external17"].reverse()
    counts = {
        "first": 352,
        "second": 352,
        "both": 272,
        "plain": 16,
        "corrected": 0,
        "lost": 0,
    }
    summary = {"methods": {name: counts.copy() for name in names}}
    return panel, summary


class OverlapCheckTests(unittest.TestCase):
    def test_counts_and_permutation(self):
        panel, summary = _fixture()
        result = _panel("train", _catalog(), {"0": [272] * 4}, panel, summary)
        self.assertEqual(
            result, {"methods": 6, "rows": 384, "external06": 64, "external17": 64}
        )

    def test_corrected_and_lost(self):
        rows = _rows()
        for row in rows:
            if not row[3] and not row[5]:
                row[6] = 3
        _, counts, totals = _audit(rows)
        self.assertEqual(counts["corrected"], 16)
        self.assertEqual(counts["lost"], 9)
        self.assertEqual(totals[0], 23)

    def test_anticipation(self):
        for col, value, error in (
            (2, 2, "first probe"),
            (4, 9, "second probe"),
            (6, 1, "prediction"),
        ):
            rows = _rows()
            rows[63][col] = value
            with self.assertRaisesRegex(ValueError, error):
                _audit(rows)

    def test_adaptive_second_in_fixed(self):
        rows = _rows()
        for row in rows[:8]:
            row[4] = 12
            row[5] = int(row[1] == 5)
        _audit(rows)
        with self.assertRaisesRegex(ValueError, "second probe"):
            _audit(rows, fixed=True)

    def test_invalid_states_probes_and_predictions(self):
        for col, value in ((0, 1), (1, 1), (2, 7), (3, 0), (4, -1), (5, True), (6, 1)):
            rows = _rows()
            rows[0][col] = value
            with self.assertRaises(ValueError):
                _audit(rows)

    def test_external_decisions_not_just_scores(self):
        panel, summary = _fixture()
        for row in panel["rows"]["external06"]:
            row[2] = 6
            row[3] = int(row[1] // 8 == 6)
        with self.assertRaisesRegex(ValueError, "external06 mismatch"):
            _panel("train", _catalog(), {"0": [272] * 4}, panel, summary)

    def test_wrong_bound_and_score(self):
        panel, summary = _fixture()
        with self.assertRaisesRegex(ValueError, "optimum"):
            _panel("train", _catalog(), {"0": [272, 272, 272, 273]}, panel, summary)
        summary["methods"]["q17"]["first"] -= 1
        with self.assertRaisesRegex(ValueError, "q17.first"):
            _panel("train", _catalog(), {"0": [272] * 4}, panel, summary)
        with self.assertRaises(ValueError):
            _same_bound({"A": [True, 2]}, {"A": [1, 2]})
