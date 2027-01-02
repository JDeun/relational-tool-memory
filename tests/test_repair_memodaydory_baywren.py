import unittest

import rtm_repair_memodaydory_baywren as b


class Safe(unittest.TestCase):
    def test_noisy(self):
        s = (((1, 1, 1, 1), 0), ((0, 0, 0, 0), 0))
        self.assertEqual([b.value(s, i) for i in range(4)], [0, 0, 0, 4])
        self.assertEqual(b.coverage(b.update(b.update(s, 0, 1), 1, 1)), 4)
