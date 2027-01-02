import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_spica as s


class TestFinite(unittest.TestCase):
    def test_count(self):
        self.assertEqual(s.count(4, 2), 35)
        self.assertEqual(len(set(s.summaries(4, 2))), 35)

    def test_distinct(self):
        lab = set()
        for rows in s.summaries(4, 2):
            lab.add(tuple(x for x in range(16) if s.encode(x, rows) == 0))
        self.assertEqual(len(lab), 35)

    def test_order(self):
        self.assertEqual(s.codes((3, 2), 2), [0, 1, 3, 2])
        self.assertEqual(s.check((3, 2), 2), 8)

    def test_pool(self):
        self.assertEqual(
            s.group([(1, 0), (2, 0), (0, 1), (0, 4)], (3,), 2), [(1, 4), (2, 1)]
        )

    def test_no_bits(self):
        self.assertEqual(list(s.summaries(3, 0)), [()])
        self.assertEqual(s.codes((), 3), [0] * 8)

    def test_tie(self):
        class Example:
            points = (Q(0), Q(1, 2), Q(1))
            here = ((1,) * 8, (2,) * 8, (3,) * 8)
            after = ((4,) * 8, (5,) * 8, (6,) * 8)

        fn = s.scorer(Example())
        self.assertEqual([fn(i, 4 - i) for i in range(5)], [4, 16, 8, 20, 12])
