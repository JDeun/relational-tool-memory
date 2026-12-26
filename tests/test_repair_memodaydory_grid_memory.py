"""Synthetic checks for paired cross-validation, ablation and restoration."""

import unittest
from itertools import combinations

import numpy as np
from rtm_repair_memodaydory_grid_bayes import posterior
from rtm_repair_memodaydory_grid_memory import _trust, signals


def _centered_dual(rows, query):
    def features(context, setting):
        bits = [2 * int(b) - 1 for b in f"{context:03b}{setting}"]
        return bits + [a * b for a, b in combinations(bits, 2)]

    x = np.array([features(x, s) for x, s, _ in rows])
    test = np.array([features(query, i) for i in range(2)])
    y = np.array([1 if b else -1 for _, _, b in rows])
    design = x - x.mean(axis=0)
    dual = np.linalg.solve(design @ design.T + np.eye(len(rows)), y - y.mean())
    return y.mean() + (test - x.mean(axis=0)) @ design.T @ dual


class GridMemoryTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            (x, o, (x + o) % 3 == 1) for x in (5, 3, 1, 4, 2, 6) for o in (1, 0)
        ]

    def test_paired_holdout_and_edit(self):
        before = self.rows.copy()
        out = signals(self.rows, 0)
        self.assertEqual(before, self.rows)
        errors = []
        for x in range(1, 7):
            train = [row for row in self.rows if row[0] != x]
            target = np.array([1 if (x + i) % 3 == 1 else -1 for i in range(2)])
            scores = posterior(train, x)["scores"]
            errors.extend((scores - target) ** 2)
        np.testing.assert_allclose(
            out["tau"], np.full(2, max(0.0, 1.0 - np.mean(errors) / 2))
        )
        np.testing.assert_array_equal(out["q"], out["tau"] * out["score"])
        np.testing.assert_array_equal(out["q"], out["restored"])
        edited = before.copy()
        edited[1] = (5, 0, not before[1][2])
        np.testing.assert_array_equal(signals(edited, 0)["q"], out["bad"])
        for k, v in out.items():
            self.assertEqual(v.dtype, np.float64)
            expected = {"mass": (16,), "joint": (2, 2)}.get(k, (2,))
            self.assertEqual(v.shape, expected)

    def test_single_and_swapped(self):
        out = signals(self.rows, 7)
        changed = [(x, i, b if i == 0 else not b) for x, i, b in self.rows]
        own = signals(changed, 7)
        swapped = signals([(x, 1 - i, b) for x, i, b in self.rows], 7)
        for k in ("single", "singleScore"):
            self.assertEqual(out[k][0], own[k][0])
        for k in (
            "q",
            "tau",
            "score",
            "single",
            "singleScore",
            "near",
            "ridge",
            "variance",
        ):
            np.testing.assert_allclose(out[k][::-1], swapped[k], atol=1e-14)
        np.testing.assert_allclose(out["joint"].T, swapped["joint"])
        self.assertEqual(_trust(self.rows[:2]), 0.0)
        self.assertEqual(_trust([]), 0.0)

    def test_controls(self):
        out = signals(self.rows, 0)
        near = [
            np.mean([1 if (x + i) % 3 == 1 else -1 for x in (1, 2, 4)])
            for i in range(2)
        ]
        np.testing.assert_allclose(out["near"], near)
        for query in (0, 7):
            np.testing.assert_allclose(
                signals(self.rows, query)["ridge"],
                _centered_dual(self.rows, query),
                atol=1e-13,
            )
        constant = [(x, i, True) for x, i, _ in self.rows]
        np.testing.assert_array_equal(signals(constant, 0)["ridge"], [1.0, 1.0])

    def test_validation(self):
        for rows, query in (
            (self.rows, 1),
            (self.rows[:-1], 7),
            (self.rows[:-1] + [self.rows[0]], 7),
        ):
            with self.assertRaises(ValueError):
                signals(rows, query)
