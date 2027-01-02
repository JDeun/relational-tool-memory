import unittest
from fractions import Fraction

import rtm_repair_memodaydory_sesame as s


class SesameTest(unittest.TestCase):
    def test_fixed_next_read_hides_a_nonzero_write(self):
        x = s.WITNESS
        self.assertEqual(s.dot(s.Q5, x), 0)
        self.assertEqual(s.dot(s.Q6, s.advance(x, s.K6)), 0)
        self.assertEqual(s.dot(s.Q7, s.advance(x, s.K7)), Fraction(-3, 4))

    def test_two_successors_span_three_coordinates_with_current_read(self):
        rows = [s.Q5, s.advance(s.Q6, s.K6)]
        self.assertEqual(s.rank(rows), 2)
        self.assertEqual(s.rank([*rows, s.advance(s.Q7, s.K7)]), 3)
        self.assertEqual(s.rank([*rows, (1, 2, 0)]), 2)

    def test_independent_binary_payload(self):
        counts = s.capacity(2)
        self.assertEqual(counts["states"], 1 << 24)
        self.assertEqual(counts["pairs"], 1 << 29)
        self.assertEqual(counts["extra_bits_required"], 5)
        self.assertFalse(counts["fits_without_external_record"])
