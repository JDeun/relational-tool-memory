"""Synthetic extremal cases for the workload verifier."""

import unittest

from rtm_repair_memodaydory_loadcheck import verify


class LoadCheck(unittest.TestCase):
    def test_tangent_between_strictly_passing_batches(self):
        # H_B=1. Before the perturbation the time slack is
        # 420*(H_A-4)^2, zero only at a nonuniform interior mixture.
        rows = [(21 * (8 * x - 16), x, 1, 20 * x, 1, 1) for x in (3, 6)]
        self.assertEqual(verify(rows, 10000), (True, True, True, True))
        # One extra unit in A's time keeps both individual batches within
        # budget but breaks the budget at the 2:1 mixture.
        slower = [(ta + 1, *tail) for ta, *tail in rows]
        self.assertEqual(verify(slower, 0), (True, True, True, True))
        self.assertEqual(verify(slower, 10000), (True, True, False, True))
        for row in slower:
            self.assertTrue(verify([row, row], 10000)[2])

    def test_partial_mixture_exact_boundary(self):
        # Slack is 1680*(H_A-4)^2 - 420. H_A ranges from
        # 5-bp/10000 to 5+bp/10000, with the first tie at 4.5.
        rows = [(84 * (8 * x - 16) + 21, x, 1, 80 * x, 1, 1) for x in (4, 6)]
        self.assertTrue(verify(rows, 5000)[2])
        self.assertFalse(verify(rows, 5001)[2])

    def test_zero_diagonal_negative_cross_term(self):
        # Both endpoints tie on time per hit, but their midpoint fails.
        rows = [(21 * x * x, x, 1, 20 * x, 1, 1) for x in (2, 7)]
        self.assertEqual(verify(rows, 10000), (True, True, False, True))
        self.assertEqual(verify(rows[:1] * 8, 10000), (True, True, True, True))

    def test_peak_uses_exact_support(self):
        rows = [(1, 3, 105, 1, 2, 99), (1, 3, 100, 1, 2, 100)]
        self.assertEqual(verify(rows, 9999), (True, True, True, True))
        self.assertEqual(verify(rows, 10000), (True, True, True, False))
        self.assertEqual(verify(rows[::-1], 10000), verify(rows, 10000))

    def test_independent_accuracy_positivity_and_time(self):
        rows = [(1, 3, 1, 1, 2, 1), (1, 1, 1, 1, 0, 1)]
        self.assertEqual(verify(rows, 9999), (True, True, True, True))
        self.assertEqual(verify(rows, 10000), (False, True, False, True))
        self.assertEqual(
            verify([(1, 0, 1, 1, 3, 1)] * 2, 0), (False, False, False, True)
        )
        rows = [(1, 4, 1, 3, 1, 1), (1, 1, 1, 3, 2, 1)]
        self.assertTrue(verify(rows, 4999)[1])
        self.assertEqual(verify(rows, 5000), (True, False, True, True))

    def test_large_exact_inputs_and_plain_bools(self):
        scale = 10**40
        row = (21 * scale, 8, 21 * scale, 20 * scale, 8, 20 * scale)
        result = verify([row] * 8, 1234)
        self.assertIs(type(result), tuple)
        self.assertTrue(all(type(value) is bool for value in result))
        self.assertEqual(result, (True, False, True, True))
        worse = (row[0] + 1, 8, row[2] + 1, *row[3:])
        self.assertEqual(verify([row, worse], 0), (True, False, False, False))

    def test_invalid_counts_types_ranges_and_shapes(self):
        good = (1, 2, 1, 1, 1, 1)
        for bp in (-1, 10001, True, False, 2.0):
            with self.assertRaises(ValueError if type(bp) is int else TypeError):
                verify([good, good], bp)
        for rows in ([], [good], [good] * 9, [good, good[:-1]], [good, (*good, 1)]):
            with self.assertRaises(ValueError):
                verify(rows, 0)
        for c in range(6):
            for val in (-1, True, False, 1.0, 9 if c in (1, 4) else 0):
                row = (*good[:c], val, *good[c + 1 :])
                error = ValueError if type(val) is int else TypeError
                with self.subTest(c=c, val=val), self.assertRaises(error):
                    verify([row, good], 0)
