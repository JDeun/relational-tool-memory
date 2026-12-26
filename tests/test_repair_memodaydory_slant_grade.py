"""Toy asymmetric worlds only. The full panel is never built."""

import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_slant_grade as slant


def toy():
    labels = [1, 0, 0, 0, 1, 1, 1, 0]
    majority = [0] * 4 + [1] * 4
    bits = "".join(str(y) * 2 for y in labels)
    pred = {k: {"bits": bits, "defer": "0" * 16} for k in slant.ARMS}
    pred["prior"]["bits"] = pred["raw"]["bits"] = "0" * 8 + "1" * 8
    pred["edited"]["bits"] = "".join(str(1 - y) * 2 for y in labels)
    pred["withdrawn"]["defer"] = "1" * 16
    return pred, labels, [5] * 4 + [6] * 4, [1] * 4 + [3] * 4, majority


class TestSlant(unittest.TestCase):
    def test_majority_and_fix_counts(self):
        result = slant._seed(*toy())
        self.assertTrue(result["improved"])
        arms = result["arms"]
        self.assertEqual(arms["balanced"]["fixedVsRaw"], 4)
        self.assertEqual(arms["balanced"]["bothLanguagesCorrect"], 8)
        self.assertEqual(arms["prior"]["correct"], 12)
        self.assertEqual(arms["prior"]["byBitCount"], {"1": 6, "3": 6})
        self.assertEqual(arms["prior"]["leaveOneToolOut"], {"5": 6, "6": 6})
        self.assertEqual(arms["edited"]["flipsVsBalanced"], 16)
        self.assertEqual(arms["edited"]["lostVsRaw"], 12)

    def test_gate_per_seed(self):
        pred, labels, tools, weights, prior = toy()
        other = toy()[0]
        other["raw"]["bits"] = other["balanced"]["bits"]
        predictions = dict(zip(slant.SEEDS, (pred, other), strict=True))
        with patch.object(slant, "_audit", return_value=(tools, weights, prior)):
            result = slant.grade([{}] * 8, labels, predictions)
            self.assertFalse(result["improved"])
            self.assertFalse(result["adopted"])
            self.assertTrue(result["seeds"]["991001"]["improved"])
            self.assertFalse(result["seeds"]["991002"]["improved"])

    def test_failed_controls(self):
        for arm, field, value in (
            ("edited", "bits", "0" * 16),
            ("withdrawn", "defer", "0" * 16),
            ("restored", "bits", "0" * 16),
        ):
            pred, *args = toy()
            pred[arm][field] = value
            self.assertFalse(slant._seed(pred, *args)["checks"][arm])

    def test_reject(self):
        with self.assertRaises(ValueError):
            slant.grade([], [], {})
        for arm, field, value in (
            ("prior", "bits", "0" * 16),
            ("posterior", "bits", "0" * 16),
            ("folded", "defer", "0000"),
            ("plain", "bits", "2" * 16),
        ):
            pred, *args = toy()
            pred[arm][field] = value
            with self.assertRaises(ValueError):
                slant._seed(pred, *args)

    def test_two_orientations(self):
        for t in (40, 41):
            row, target = slant._world(t, 1, 0, 0, 0)
            self.assertEqual(target, 1)
            self.assertEqual(row["chosen"], 17 if t == 40 else 30)
            a, b = row["probes"][0]
            self.assertEqual(a[2] ^ b[2], int(t == 40))
            self.assertFalse(slant._same([0], [False]))
