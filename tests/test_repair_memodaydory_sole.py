import unittest

import rtm_repair_memodaydory_sole as s


class Encoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.half = s.Format(10)
        cls.brain = s.Format(7)

    def test_units(self):
        for fmt, one, inf, power in (
            (self.half, 0x3C00, 0x7C00, 24),
            (self.brain, 0x3F80, 0x7F80, 133),
        ):
            self.assertEqual(fmt.one, one)
            self.assertEqual(fmt.inf, inf)
            self.assertEqual(fmt.integer(one), 1 << power)
            self.assertEqual(fmt.integer(s.SIGN | 1), -1)
            self.assertEqual(fmt.integer(fmt.normal), fmt.normal)

    def test_even_ties(self):
        for f in (self.half, self.brain):
            delta = f.unit // f.normal
            self.assertEqual(f.round_nearest(f.unit + delta // 2), f.one)
            self.assertEqual(
                f.round_nearest(-f.unit - 3 * delta // 2), s.SIGN | f.one + 2
            )

    def test_signed_zero(self):
        for f in (self.half, self.brain):
            self.assertEqual(f.unpack(f.pack(s.SIGN, 0)), (s.SIGN, 0))
            self.assertEqual(f.offset(s.SIGN, 1)[1:], (0, 1))

    def test_smallest_subnormal(self):
        for f in (self.half, self.brain):
            self.assertEqual(f.unpack(f.pack(1, 1)), (1, 1))
            self.assertEqual(f.offset(1, 1)[1:], (0, 1))

    def test_invalid(self):
        for f in (self.half, self.brain):
            with self.assertRaises(OverflowError):
                f.pack(f.maximum + 1, 1)
            with self.assertRaises(ValueError):
                f.pack(f.inf, 1)
            with self.assertRaises(ValueError):
                f.unpack(f.inf + 1)
            with self.assertRaises(ValueError):
                f.pack(0, 2)
            with self.assertRaises(ValueError):
                f.offset(f.one + 1, 0)
