"""COVE hand examples and an exhaustive two-grid consistency check."""

import unittest
from fractions import Fraction as F

from rtm_repair_memodaydory_cove_exact import exact, pick, verify

HALF = F(1, 2)


class CoveExact(unittest.TestCase):
    def test_effect_actions(self):
        for lane in (0, 1):
            rows = exact((HALF, HALF, lane, 0), (0, 1))
            self.assertEqual(rows[lane], (HALF, F(1, 5), F(4, 5), F(4, 5), F(4, 25)))
            self.assertEqual(rows[1 - lane], (HALF, HALF, HALF, HALF, F(1, 4)))
            self.assertEqual(rows[4], (0, HALF, HALF, HALF, F(1, 4)))
            self.assertEqual(pick(rows), lane)
            self.assertTrue(all(type(x) is F for row in rows for x in row))

    def test_orientation(self):
        # With role zero and E=(0,1), Y is W itself.
        rows = exact((0, 1, HALF, HALF), (0, 0))
        self.assertEqual(rows[2], (HALF, F(1, 10), F(9, 10), F(9, 10), F(9, 100)))
        self.assertEqual(pick(rows), 2)

    def test_conditional_role_inverts_context(self):
        # Y is 1-C. A positive C report has probability 3/10.
        rows = exact((0, 1, 0, F(1, 4)), (1, 0))
        self.assertEqual(rows[3], (F(3, 10), F(27, 28), F(1, 4), F(9, 10), F(9, 112)))
        self.assertEqual(rows[4], (0, F(3, 4), F(3, 4), F(3, 4), F(3, 16)))
        self.assertEqual(pick(rows), 3)

    def test_unequal_role_denominators(self):
        rows = exact((0, 1, 0, HALF), (F(1, 3), F(3, 4)))
        self.assertEqual(rows[4][1], F(13, 24))
        self.assertEqual(rows[3], (HALF, F(3, 8), F(17, 24), F(2, 3), F(127, 576)))
        self.assertEqual(pick(rows), 3)

    def test_indistinguishable_xor(self):
        # Learning either C or W alone cannot reveal their fair XOR.
        rows = exact((0, 1, HALF, HALF), (0, 1))
        self.assertTrue(all(row[1:] == rows[4][1:] for row in rows))
        self.assertEqual(pick(rows), 4)

    def test_skip_precedes_brier(self):
        # Even the negative report leaves a 9/13 posterior. Both calls
        # and skipping predict success, despite the call reducing Brier.
        rows = exact((F(9, 10), 0, 0, 0), (0, 0))
        self.assertEqual(rows[0][1], F(9, 13))
        self.assertEqual(rows[0][3], rows[4][3])
        self.assertLess(rows[0][4], rows[4][4])
        self.assertEqual(pick(rows), 4)

    def test_call_ties(self):
        rows = exact((HALF, HALF, HALF, HALF), (0, 1))
        self.assertEqual(rows[0], rows[1])
        self.assertEqual(pick(rows), 0)
        # Equal accuracy at the same prior, but the second signal has
        # unequal branch sizes and lower posterior variance on average.
        rows[0] = (HALF, F(1, 4), F(3, 4), F(3, 4), F(3, 16))
        rows[1] = (F(3, 4), F(0), F(2, 3), F(3, 4), F(1, 6))
        self.assertEqual(pick(rows), 1)

    def test_invalid(self):
        for means, roles in [
            ((0, 0, 0), (1, 1)),
            ((0, 0, 0, 0), (1, 2)),
            ((0, 0, True, 0), (1, 1)),
        ]:
            with self.assertRaises(ValueError):
                exact(means, roles)
        with self.assertRaises(ValueError):
            pick([])

    def test_grids(self):
        self.assertEqual(verify(), 3**6 + 2**6)
