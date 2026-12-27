import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_conch as c


class ReversibleColumns(unittest.TestCase):
    def test_negative_pivot(self):
        self.assertEqual(c.header((2, -5, 3)), (2, Q(3, 5)))

    def test_cycle(self):
        self.assertEqual(c.header((1, 2, 3)), (0, -Q(1, 3)))

    def test_bad_query(self):
        with self.assertRaises(ValueError):
            c.header((0, 0, 0))

    def test_rational(self):
        q = (Q(-2), Q(3), Q(1, 2))
        p = (Q(5), Q(0), Q(-7, 5))
        for s in c.SIGNS:
            y = c.encode(p, s, c.header(q))
            self.assertEqual(c.dot(q, y), c.dot(q, p))
            self.assertEqual(c.decode(y, c.header(q)), (p, s))

    def test_open_endpoints(self):
        for x in (-3, -1, 0, 1, 3):
            with self.assertRaises(ValueError):
                c.decode((x, 0, 0), (0, Q()))

    def test_no_float_sqrt(self):
        self.assertEqual(c.exact_root(Q(49, 9)), Q(7, 3))
        with self.assertRaises(ValueError):
            c.exact_root(2)

    def test_sharing(self):
        price = c.layout(5, 3)
        self.assertEqual(price["one_shared_header_bits"], 3)
        self.assertEqual(price["joint_independent_header_bits"], 7)
