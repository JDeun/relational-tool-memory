import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_knifetail as k


class KnifetailTest(unittest.TestCase):
    def test_positions(self):
        log = ((), (-1, 1), (1,))
        self.assertEqual(
            list(k.edits(log)),
            [
                log,
                ((), (1, 1), (1,)),
                ((), (-1, -1), (1,)),
                ((), (-1, 1), (-1,)),
            ],
        )
        self.assertEqual(k.coordinate((0, 2, 1), 1), (1, "Y"))

    def test_same_answer_can_require_distinct_codes(self):
        rows = {
            ((1, 1),): (1, 1, 1),
            ((1, -1),): (1, -1, 1),
            ((-1, 1),): (1, 1, -1),
        }
        book = k.codebook((2,), rows, 1)
        self.assertEqual(book["bits"], 2)
        self.assertEqual(book["bits_if_current_output_free"], 2)
        self.assertEqual(book["decoder_cells"], 9)
        self.assertEqual(book["encoder_bits"], 8)
        self.assertEqual(book["collision"]["after"], [1, -1])

    def test_constant_rows(self):
        rows = {((s,),): (-1, -1) for s in (-1, 1)}
        book = k.codebook((1,), rows, 1)
        self.assertEqual(book["bits"], 0)
        self.assertIsNone(book["collision"])

    def test_short_fixed_path(self):
        model = k.r.Model("common", Q(2, 3), Q(1, 5), Q(4, 9), Q(1, 7))
        log = ((1,),)
        expected = (30, 0, 0, 6, 9, 0, 0, 5)
        self.assertEqual(k.integrate(model, log), expected)
        self.assertEqual(k.replay(model, log), expected)
