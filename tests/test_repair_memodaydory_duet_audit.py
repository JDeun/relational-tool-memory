"""Toy four-selector checks without any device, target file or model."""

import json
import unittest

import rtm_repair_memodaydory_duet_audit as check


def toy(invert=False):
    # Four synthetic selectors under one tool outside the validation range.
    rows = []
    for j, (left, right) in enumerate(((1, 1), (1, 0), (0, 1), (0, 0))):
        chosen = 28 if invert else 19
        row = {
            "x": 3,
            "past": [[0, 0, 0], [0, 1, 0], [3, 0, 0]],
            "probes": [
                [[chosen, 0, 0], [chosen, 1, left ^ int(invert)]],
                [[21, 0, 0], [21, 1, right]],
                [[31, 0, 0], [31, 1, 1]],
            ],
            "chosen": chosen,
        }
        rows.append((50, j, row, left))
    return rows


class TestIsolation(unittest.TestCase):
    def test_direct_and_complement(self):
        for invert in (True, False):
            summary = check._summarize(toy(invert))
            json.dumps(summary, allow_nan=False)
            self.assertEqual(
                summary["counts"],
                {
                    "chosen": 4,
                    "before": 2,
                    "orthogonal": 2,
                    "irrelevant": 2,
                    "withdrawn": 2,
                },
            )
            self.assertEqual(summary["ambiguous"]["chosen"], 0)
            self.assertEqual(summary["ambiguous"]["orthogonal"], 2)
            self.assertEqual(summary["selectorsPerHistory"]["chosen"], 2)
            self.assertEqual(summary["selectorUniqueIfJoined"], 4)
            self.assertEqual(summary["matchedPairs"], 2)
            self.assertEqual(summary["bothCorrectDirect"], 2)
            self.assertEqual(summary["allOppositePairs"], 4)

    def test_wrong_choice_readout(self):
        rows = toy()
        with self.assertRaises(ValueError):
            check._summarize([(t, j, row, 1 - y) for t, j, row, y in rows])

    def test_hidden_information_leak(self):
        rows = toy()
        rows[-1][2]["past"][0][2] = 1
        with self.assertRaises(ValueError):
            check._summarize(rows)

    def test_selector_duplication(self):
        rows = toy()
        rows[1] = rows[0]
        with self.assertRaises(ValueError):
            check._summarize(rows)

    def test_strict_types(self):
        ref = {"x": 3, "call": [[0, 1, 1]]}
        self.assertTrue(check._identical(ref, ref))
        for wrong in (True, 1.0, "1"):
            self.assertFalse(check._identical({"x": 3, "call": [[0, 1, wrong]]}, ref))
        self.assertFalse(check._identical({**ref, "j": 1}, ref))
        with self.assertRaises(ValueError):
            check.audit([], [])

    def test_missing_anchor(self):
        base = ((0, 0, 1), (0, 1, 0))
        self.assertEqual(check._support(base + ((19, 0, 0),)), set(range(4)))
        self.assertEqual(check._support(base + ((19, 0, 0), (19, 1, 1))), {2, 3})
