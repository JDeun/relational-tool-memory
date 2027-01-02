"""Small, off-grid tests of WEIR's directional projections."""

import unittest
from dataclasses import replace
from fractions import Fraction as F

import rtm_repair_memodaydory_eddy_law as e
import rtm_repair_memodaydory_weir as w


class Weir(unittest.TestCase):
    def setUp(self):
        self.case = e.Case(
            (1, 0),
            (F(5, 13), F(-12, 13)),
            F(3, 7),
            F(4, 7),
            F(2, 9),
            ((-1, 1), (3, 2)),
            (-2, 1),
            (F(9, 8), -1),
            (((F(3, 5), F(4, 5)), F(4, 9), (2, 1)), ((1, 0), F(1, 5), (-2, 2))),
            (
                ((0, 1), F(5, 6), (1, 4)),
                ((F(3, 5), F(-4, 5)), F(1, 8), (4, 1)),
                ((1, 0), F(2, 3), (-3, 1)),
            ),
        )

    def test_change(self):
        case = self.case
        other = w.edit(case, True, True, True)
        self.assertEqual(other.key, (0, 1))
        self.assertEqual(other.beta, F(4, 7))
        new = e.replay(other)[1]
        old = e.replay(case)[1]
        delta, omit = w.correction(case, other)
        self.assertEqual(w.add(old, delta), new)
        self.assertNotEqual(delta, omit)
        self.assertEqual(w.correction(other, case)[0], w.mul(-1, delta))

    def test_boundary(self):
        case = self.case
        self.assertEqual(w.correction(case, case)[0], (0, 0))
        with self.assertRaises(ValueError):
            w.correction(case, replace(case, query=(1, 0)))
        with self.assertRaises(ValueError):
            w.correction(case, replace(case, tail_decay=F(1, 4)))
        with self.assertRaises(ValueError):
            w.responses((1, 0), 4)

    def test_projection(self):
        case = self.case
        before = e._token(case.state, 1, case.early)
        q, c = w.project(case.query, case.early)
        for j in range(2):
            self.assertEqual(
                w.dot(q, [x[j] for x in case.state]) + c[j],
                w.dot(case.query, [x[j] for x in before]),
            )
