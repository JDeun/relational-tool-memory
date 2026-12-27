import unittest

import rtm_repair_memodaydory_alpinewren as a


class NoNewSignal(unittest.TestCase):
    def test_known(self):
        s = [(1, 3, 5)] * 4
        loss, x, y, n = a.costs(s, [(2, 2, 2, 2)], 2)
        self.assertEqual(x + y + n, 0)
        self.assertEqual(loss[0], loss[-1])
