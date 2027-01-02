"""Small analytic cases for exact signed relay feasibility."""

import json
import unittest
from fractions import Fraction as Q
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_conecheck as audit


class ConeCheck(unittest.TestCase):
    def test_exact_squared_distance(self):
        # x >= 1 and -x + 2y >= 2 intersect at (1, 3/2).
        normals = (audit._exact((1, 0)), audit._exact((-1, 2)))
        for bounds, answer in (
            ((1, 2), Q(13, 4)),
            ((1, -2), Q(1)),
            ((-1, 2), Q(4, 5)),
            ((-1, -2), Q(0)),
        ):
            self.assertEqual(audit._minimum(normals, audit._exact(bounds)), answer)
        with self.assertRaises(ValueError):
            audit._minimum((normals[0],) * 2, audit._exact((1, 1)))

    def test_no_tolerance_on_budget_or_signs(self):
        axes = tuple(map(audit._exact, np.eye(2)))
        cap = 0.05
        lo = np.nextafter(cap, 0)
        hi = np.nextafter(cap, 1)
        for need, flag, z, valid in (
            (lo, True, [cap, 0], True),
            (lo, True, [cap, 1e-100], False),
            (cap, True, [cap, 0], False),
            (cap, False, [0, 0], False),
            (hi, False, [0, 0], True),
            (hi, False, [0, 1e-100], False),
            (lo, False, [0, 0], False),
        ):
            args = (axes, audit._exact((need, -1)), cap, flag, z)
            if valid:
                audit._certify(*args)
            else:
                with self.assertRaises(ValueError):
                    audit._certify(*args)

    def test_interference_changes_early_feasibility(self):
        args = (
            np.eye(2),
            np.array([[0.04, 1], [0.01, 1]]),
            (-1, 1),
            np.diag([0.5, 1]),
            0.05,
            True,
            [-0.05, 0],
        )
        audit._row(*args, False, [0, 0])
        with self.assertRaises(ValueError):
            audit._row(*args, True, [-0.05, 0])

    def test_preserve_products_before_rounding(self):
        small = 2.0**-52
        state = np.array([[0.0, 1], [1.0, 1]])
        # (1+e)(1-e)-1 is strictly negative but rounds to zero in FP64.
        move = np.array([[1 + small, -1], [0, 1]])
        edit = np.array([(1 - small) / 32, 1 / 32])
        self.assertEqual((1 + small) * edit[0] - edit[1], 0.0)
        audit._row(np.eye(2), state, (-1, 1), move, 0.05, True, [-0.01, 0], True, edit)

    def test_structure_and_replay(self):
        signs = (-1, 1)
        rows = np.array(
            list(
                product(
                    signs, signs, (0,), signs, range(3), range(3), (0, 1, 4), range(8)
                )
            ),
            dtype=np.int64,
        )
        axes, _, state, move, cap = audit._physics(rows)
        arrays = {
            "rows": rows,
            "axes": axes,
            "state": state,
            "transport": move,
            "cap": cap,
            "early": np.ones(len(rows), bool),
            "reachable": np.ones(len(rows), bool),
            "witness": np.zeros((len(rows), 2)),
            "earlyWitness": np.zeros((len(rows), 2)),
        }
        np.testing.assert_array_equal(audit._layout(arrays), rows)
        for key, bad in (
            ("rows", rows[::-1]),
            ("axes", axes[:-1]),
            ("state", state.astype(np.float32)),
            ("cap", np.full_like(cap, np.inf)),
            ("early", arrays["early"].astype(int)),
            ("transport", move + 1e-9),
            ("earlyWitness", np.full_like(arrays["earlyWitness"], np.nan)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify({**arrays, key: bad})
        # No interference or requested change in the first geometry.
        first = {key: value[:1] for key, value in arrays.items()}
        with patch.object(audit, "_layout", return_value=rows[:1]):
            result = audit.verify(first)
            self.assertTrue(
                json.loads(json.dumps(result, allow_nan=False))["reproduced"]
            )
            first["witness"][0] = 1
            with self.assertRaises(ValueError):
                audit.verify(first)


if __name__ == "__main__":
    unittest.main()
