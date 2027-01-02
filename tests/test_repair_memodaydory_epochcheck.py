"""Analytic geometry and tamper tests for the independent synthetic audit."""

import json
import unittest
from itertools import product
from math import sqrt

import numpy as np
from rtm_repair_memodaydory_epochcheck import _dual, _replay, verify


class EpochCheck(unittest.TestCase):
    def test_zero_one_and_two_binding_constraints(self):
        v = sqrt(3) / 2
        normal = np.tile([[1, 0], [-0.5, v]], (4, 1, 1))
        rhs = np.array([[-1, -1], [1, -2], [-2, 1], [1, 1]])
        edits, error = _dual(normal, rhs)
        expected = [[0, 0], [1, 0], [-0.5, v], [1, sqrt(3)]]
        np.testing.assert_allclose(edits, expected, atol=1e-14, rtol=0)
        self.assertLess(error, 1e-14)

    def test_before_interference(self):
        row = (-1, 1, 0, 1, 1, 1, 0, 0)
        values, edits, feasible, _, _ = _replay(np.array([row]))
        delta = 0.05 * sqrt(3) / 2
        base = [-0.025, 0.025]
        protected = [-0.025 + delta, 0.025]
        joint = [0.0005, 0.025 + 0.0255 / 2]
        np.testing.assert_allclose(
            values[:5, 0] * sqrt(2.000002),
            [base, protected, protected, protected, joint],
            atol=1e-15,
            rtol=0,
        )
        np.testing.assert_allclose(edits[:, 0], [[delta, -0.025], [0.0255, 0]])
        self.assertTrue(feasible[0])

    def test_decay_then_delayed_and_joint(self):
        rows = np.array(
            [
                [-1, 1, 0, 1, 0, 0, 1, 0],
                [-1, -1, 0, -1, 0, 0, 4, 3],
                [-1, 1, 0, -1, 2, 2, 4, 6],
            ]
        )
        scores, edits, feasible, cap, _ = _replay(rows)
        delta = (scores[1:3, 0, 0] - scores[0, 0, 0]) * sqrt(2.000002)
        np.testing.assert_allclose(delta, 0.049 * np.array([1 - 0.5 / 1.000001, 1]))
        # The delayed single-target rule cannot repair a drifted neighbor.
        self.assertTrue(feasible[1])
        np.testing.assert_array_equal(edits[0, 1], [0, 0])
        self.assertAlmostEqual(scores[4, 1, 1] * sqrt(2.000002), -0.0005)
        # With a contracted norm, the joint optimum is out of reach.
        self.assertFalse(feasible[2])
        self.assertLess(cap[2], 0.05 * 0.98**4)
        self.assertAlmostEqual(np.linalg.norm(edits[0, 2]), cap[2])
        np.testing.assert_array_equal(edits[1, 2], edits[0, 2])

    def test_capture_validation(self):
        signs = (-1, 1)
        grid = product(
            signs, signs, (0,), signs, range(3), range(3), (0, 1, 4), range(8)
        )
        rows = np.asarray(list(grid), dtype=np.int64)
        scores, edits, feasible, _, _ = _replay(rows)
        arrays = {
            "rows": rows,
            "scores": scores,
            "edits": edits,
            "restored": scores[0].copy(),
            "feasible": feasible,
        }
        result = verify(arrays)
        self.assertTrue(json.loads(json.dumps(result, allow_nan=False))["reproduced"])
        for key, bad in (
            ("rows", rows[::-1]),
            ("rows", rows.astype(np.int32)),
            ("scores", scores[:, :-1]),
            ("scores", scores * 1.01),
            ("scores", -scores),
            ("restored", scores[0] + 1e-6),
            ("edits", edits + 1e-6),
            ("edits", np.full_like(edits, np.nan)),
            ("feasible", ~feasible),
            ("feasible", feasible.astype(int)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify({**arrays, key: bad})


if __name__ == "__main__":
    unittest.main()
