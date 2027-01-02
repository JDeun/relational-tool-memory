import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_fluke as f


class BoundedWord(unittest.TestCase):
    def test_format_limits(self):
        for name, unit, limit, step in (
            ("fp16", 0x3C00, 0x7C00, 24),
            ("bf16", 0x3F80, 0x7F80, 133),
        ):
            fmt = f.FORMATS[name]
            self.assertEqual((fmt.unit, fmt.limit), (unit, limit))
            self.assertEqual(fmt.magnitude(unit), 1)
            self.assertEqual(fmt.magnitude(1), Q(1, 2**step))

    def test_zero_sign(self):
        for fmt in f.FORMATS.values():
            self.assertEqual(f.encode(fmt, 0, 1, fmt.unit), f.SIGN)
            self.assertEqual(f.encode(fmt, f.SIGN, 0, fmt.unit), fmt.unit + 1)
            self.assertEqual(f.decode(fmt, fmt.unit + 1, fmt.unit), (f.SIGN, 0))

    def test_last_finite(self):
        for fmt in f.FORMATS.values():
            self.assertEqual(
                f.decode(fmt, f.SIGN + fmt.limit - 1, fmt.maximum),
                (f.SIGN + fmt.maximum, 1),
            )

    def test_unused_and_invalid(self):
        for fmt in f.FORMATS.values():
            with self.assertRaises(ValueError):
                f.decode(fmt, 2 * (fmt.unit + 1), fmt.unit)
            with self.assertRaises(ValueError):
                f.encode(fmt, fmt.limit, 0, fmt.unit)
            with self.assertRaises(ValueError):
                f.encode(fmt, 1, 2, fmt.unit)
            with self.assertRaises(ValueError):
                f.encode(fmt, 0, 1, fmt.maximum + 1)
            with self.assertRaises(OverflowError):
                f.encode(fmt, fmt.unit + 1, 1, fmt.unit)

    def test_normal_boundary(self):
        for fmt in f.FORMATS.values():
            word = f.SIGN + (1 << fmt.fraction)
            code = f.encode(fmt, word, 1, fmt.unit)
            self.assertEqual(f.decode(fmt, code, fmt.unit), (word, 1))
