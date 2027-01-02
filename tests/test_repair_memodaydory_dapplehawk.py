import unittest

import rtm_repair_memodaydory_dapplehawk as d


class Read(unittest.TestCase):
    def test_simple(self):
        for f, n in [
            (lambda i: 2, 0),
            (lambda i: i & 2, 1),
            (lambda i: i.bit_count() % 2, 6),
        ]:
            self.assertEqual(d.raw([1] * 64, [f(i) for i in range(64)]), 64 * n)

    def test_two(self):
        self.assertEqual(d.raw([1] * 64, [(i & 3) == 0 for i in range(64)]), 96)
