import unittest

import rtm_repair_memodaydory_sandprion as t


class Order(unittest.TestCase):
    def test_noncommute(self):
        a, b = [t.c.leaves(1, x) for x in range(2)]
        self.assertNotEqual(t.mul(a, b), t.mul(b, a))
        self.assertEqual(t.mul(a, t.IDENTITY), a)

    def test_padding(self):
        x = (0, 1, 1)
        self.assertEqual(t.Bank(x).read(), t.c.seq(x))
