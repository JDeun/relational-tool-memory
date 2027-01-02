"""Artificial signed evidence, exact restoration and counter interpretation."""

import unittest

import numpy as np
import rtm_repair_memodaydory_refresh as app


class Refresh(unittest.TestCase):
    def test_exact_crossing(self):
        initial = np.tile(np.array([100, 103], np.int64), (10, 1))
        ns = np.full((10, 2, 24, 3), 8, np.int64)
        ns[:, 1] = 7
        sizes = np.ones((2, 2), np.int64)
        report = app.summarize_cost(initial, ns, sizes)
        self.assertTrue(report["faster"] and report["smallerOrEqual"])
        for op in app.OPERATIONS:
            self.assertEqual(
                report[op + "Comparison"], {"winRounds": 10, "crossingEdits": 4}
            )
        ns[:, 1, :, 1] = 8
        sizes[1, 0] += 1
        report = app.summarize_cost(initial, ns, sizes)
        self.assertFalse(report["faster"])
        self.assertFalse(report["smallerOrEqual"])
        self.assertIsNone(report["flip_bothComparison"]["crossingEdits"])
        with self.assertRaises(ValueError):
            app.summarize_cost(initial, ns[:, 1], sizes)

    def test_two_views_of_same_group(self):
        rng = np.random.default_rng(97831)
        layers = (rng.normal(size=(8, 10)), rng.normal(size=(16, 5)))
        signed = np.array([1, -1, -1, 1, 1, 1, 1, 1, -1, -1, 1, -1, 1, 1, -1, 1], float)
        targets = (-signed[::2] * signed[1::2], signed)
        pair = np.array([1, 4, 6, 7])
        row = (pair[:, None] * 2 + np.arange(2)).ravel()
        for method in app.METHODS:
            banks = app._build(layers, targets, method)
            original = [bank.weight.copy() for bank in banks]
            change0 = ((pair, targets[0][pair]), (row, -signed[row]))
            new = app._update(banks, change0)
            self.assertEqual(original[0].tobytes(), new[0].tobytes())
            self.assertNotEqual(original[1].tobytes(), new[1].tobytes())
            change1 = (
                (pair, -targets[0][pair]),
                (row, signed[row] * np.tile([-1, 1], 4)),
            )
            changed = app._update(banks, change1)
            for a, b in zip(original, changed, strict=True):
                self.assertFalse(np.array_equal(app._hash(a), app._hash(b)))
            app._update(banks, ((pair, None), (row, None)))
            restored = app._update(
                banks, ((pair, targets[0][pair]), (row, signed[row]))
            )
            for a, b in zip(original, restored, strict=True):
                self.assertEqual(a.tobytes(), b.tobytes())
