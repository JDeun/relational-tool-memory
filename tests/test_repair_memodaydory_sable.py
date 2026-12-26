import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_sable as s


class SignCode(unittest.TestCase):
    def test_dc(self):
        self.assertEqual(s.encode((1,) * 4, False), s.encode((-1,) * 4, False))
        self.assertEqual(s.encode((1,) * 4), (Q(1, 8), 0, 0))
        self.assertEqual(s.decode((Q(-1, 8), 0, 0)), (-1,) * 4)

    def test_mixed(self):
        x = (-1, 1, 1, 1)
        self.assertEqual(s.encode(x), (Q(-7, 16), Q(-1, 2), Q(-1, 2)))
        self.assertEqual(s.decode((Q(-13, 32), Q(-17, 32), Q(-15, 32))), x)
        with self.assertRaises(ValueError):
            s.encode((1, 0, -1, 1))

    def test_bfloat(self):
        self.assertTrue(s.bf16_exact(-Q(129, 128)))
        self.assertFalse(s.bf16_exact(Q(257, 256)))
        self.assertTrue(s.bf16_exact(Q(2) ** -133))
        self.assertFalse(s.bf16_exact(Q(2) ** -134))
        self.assertFalse(s.bf16_exact(Q(1, 3)))
        self.assertTrue(s.bf16_exact(255 * 2**120))
        self.assertFalse(s.bf16_exact(2**128))

    def test_tie(self):
        self.assertEqual(s.sign(0), -1)
        self.assertEqual(s.decode((0, 0, 0)), (-1,) * 4)
        self.assertEqual(s.distance((1, 3, -5), (-3, 1, 2)), 7)
