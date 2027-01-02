"""Toy-only tests for the post-undo attribution report."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_divide_opposite import dissect, report


def toy():
    scores = np.array(
        [
            [[1, -1], [2, 2], [-1, -1]],
            [[0, 0], [1, -1], [-1, 1]],
            [[0, 1], [0, 1], [0, 1]],
        ],
        np.float32,
    )
    yes = np.array([[True, True], [True, False], [False, True]])
    active = np.array([True, True, False])
    numeric = np.array([True, False, True])
    conflict = yes[:, 0] ^ yes[:, 1]
    return scores, yes, active, numeric, conflict


class Signs(unittest.TestCase):
    def test_corrections_and_upper_limit(self):
        a = dissect(*toy())
        self.assertEqual(a["inactive"], 1)
        self.assertEqual(a["active"]["hits"], [2, 4, 0])
        self.assertEqual(a["active"]["fixed"], 2)
        self.assertEqual(a["active"]["lost"], 0)
        self.assertEqual(sum(a["active"]["netTimes24"]), 48)
        self.assertEqual(a["active"]["unreachableBothCorrect"], [1, 0])
        self.assertEqual(a["conflict"]["pairs"], 1)
        self.assertEqual(a["invariant"]["hits"], [1, 2, 0])

    def test_reject_contaminated_inactive_and_conflict(self):
        for idx in [0, 4]:
            inputs = toy()
            inputs[idx][-1] = 0 if idx == 4 else np.arange(6).reshape(3, 2)
            with self.assertRaises(ValueError):
                dissect(*inputs)

    def test_reject_missing_verification(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            with self.assertRaises(FileNotFoundError):
                report(folder, "missing")
            (folder / "undo.json").write_text('{"seal":"bad"}')
            with self.assertRaises(ValueError):
                report(folder, "missing")
