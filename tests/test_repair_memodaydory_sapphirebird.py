import unittest

import rtm_repair_memodaydory_sapphirebird as t


class Inverse(unittest.TestCase):
    def test_inverse(self):
        a = [tuple(int(i == j) + 1 for j in t.K) for i in t.K]
        self.assertEqual(
            t.mult(t.inverse(a), a), [tuple(int(i == j) for j in t.K) for i in t.K]
        )
