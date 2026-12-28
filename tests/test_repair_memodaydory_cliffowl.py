import unittest

import rtm_repair_memodaydory_cliffowl as t


class Cap(unittest.TestCase):
    def test_one(self):
        p = t.Q(1, 3)
        self.assertEqual(t.cap(5, 1, p), 1 - (1 - p) ** 5)
        self.assertEqual(t.cap(5, 5, p), 5 * p)
        self.assertEqual(t.allocate({p: 1}, 2, 1, True), t.Q(2, 3))
