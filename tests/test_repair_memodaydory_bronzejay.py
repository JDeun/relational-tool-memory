import unittest
from math import comb

import rtm_repair_memodaydory_bronzejay as b


class Tail(unittest.TestCase):
    def test_small(self):
        for n in range(24):
            for k in range(n + 1):
                self.assertEqual(
                    b.test(n, k), 100 * sum(comb(n, j) for j in range(k, n + 1)) < 2**n
                )
