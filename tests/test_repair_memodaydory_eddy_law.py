"""Hand-worked controls with axis-aligned stop keys, outside the EDDY grid."""

import unittest
from dataclasses import replace
from fractions import Fraction as F

from rtm_repair_memodaydory_eddy_law import Case, replay, transport

X, Y = (1, 0), (0, 1)
HALF = F(1, 2)


def toy():
    return Case(
        key=X,
        query=X,
        beta=HALF,
        stop_decay=HALF,
        tail_decay=HALF,
        state=((2, 0), (0, 2)),
        value=(3, 0),
        correction=(1, -1),
        early=((X, HALF, (1, 1)), (Y, HALF, (1, -1))),
        tail=((X, HALF, (2, 1)), (Y, HALF, (3, 2)), (X, HALF, (1, 3))),
    )


def delta(case, **options):
    _, base = replay(case)
    _, new = replay(case, correct=True, **options)
    return new[0] - base[0], new[1] - base[1]


class EddyLaw(unittest.TestCase):
    def test_both_signs(self):
        case = toy()
        old, _ = replay(case)
        self.assertEqual(old, ((2, F(1, 4)), (HALF, 0)))
        for s in (1, -1):
            changed = replace(case, correction=(s, -s))
            stop, final = transport(changed)
            self.assertEqual(stop, ((s * HALF, -s * HALF), (0, 0)))
            self.assertEqual(final, (F(s, 16), F(-s, 16)))
            self.assertEqual(delta(changed), final)

    def test_changing_key_or_decay_breaks_prediction(self):
        case = toy()
        rotated = delta(case, rotate=True)
        self.assertEqual(rotated, (F(-1, 8), F(1, 32)))
        self.assertEqual(delta(case, halve=True), (F(3, 64), F(-1, 16)))
        self.assertEqual(delta(case, rotate=True, halve=True), (F(-5, 32), F(1, 32)))
        _, predicted = transport(case)
        self.assertTrue(all(x * y < 0 for x, y in zip(rotated, predicted, strict=True)))

    def test_noncommuting_suffix(self):
        case = toy()
        first, _, last = case.tail
        oblique = ((F(3, 5), F(4, 5)), HALF, (1, 2))
        case = replace(case, tail=(first, oblique, (Y, HALF, last[2])))
        expected = (F(41, 400), F(-41, 400))
        self.assertEqual(delta(case), expected)
        self.assertEqual(transport(case)[1], expected)
