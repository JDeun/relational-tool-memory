"""No panel or private archive access."""

import unittest

from rtm_repair_memodaydory_tide_transfer import analyze, historical
from test_repair_memodaydory_tide_bayes import check, toy


class History(unittest.TestCase):
    def test_effect(self):
        row = toy()
        self.assertEqual([historical(row, u) for u in [0, 1, 2, 3, 4]], [0, 1, 1, 0, 0])

    def test_conflicts(self):
        row = toy()
        probes = {"0": check(0, 1), "1": check(1, 1)}
        pred = {"before": {"bits": "11"}, "internal": {"bits": "01", "defer": "00"}}
        result = analyze([row], [probes], "01", pred, [0])
        self.assertEqual(result["all"]["oldRight"], 0)
        self.assertEqual(result["conflict"]["corrected"], 1)
        self.assertEqual(result["consistent"]["corrected"], 0)
        self.assertEqual(result["all"]["flippedRight"], 1)
        other = analyze([row], [probes], "01", pred, [1])
        self.assertEqual(other["all"]["damaged"], 1)
        self.assertEqual(other["all"]["flippedWrong"], 1)
        with self.assertRaises(ValueError):
            analyze([row], [{"0": probes["1"]}], "00", pred, [1])
