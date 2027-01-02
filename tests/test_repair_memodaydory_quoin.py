import unittest

import rtm_repair_memodaydory_quoin as q


class QuoinTest(unittest.TestCase):
    def test_product(self):
        self.assertEqual(q.independent(4, 12), (48, 144, 16, 48))
        self.assertEqual(sum(q.independent(5, 13)), 256)

    def test_precision(self):
        self.assertEqual(q.encode((2, 2), 4, 2), (2,))
        self.assertEqual(q.encode((0, 0, 5, 0), 5, 4), (0, 0, 15))
        self.assertEqual(q.encode((1, 2, 3, 4), 10, 0), (1, 2, 3))

    def test_slopes(self):
        self.assertEqual(q.slope([[0] * 4, [3, 1, 4, 1]], (1,)), [-2, -3])
        self.assertRaises(ArithmeticError, q.slope, [[0] * 4, [2, 1, 1, 2]], (0,))

    def test_ask_or_stop(self):
        rows = [[(2, 2), (2, 0), (0, 2)], [(2, 2), (1, 1), (1, 1)]]
        self.assertEqual(q.policy(rows, [0, 0], 4), [1, 2, 2, 188, 4, 0])
        self.assertEqual(q.policy(rows, [0, 1], 4), [2, 0, 1, 188, 0, 0])
