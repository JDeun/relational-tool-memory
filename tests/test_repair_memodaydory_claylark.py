import unittest

import rtm_repair_memodaydory_claylark as t


class NewRule(unittest.TestCase):
    def test_alias(self):
        x = t.measure((1, 0, 1, 0), t.Q(1, 10))
        y = t.measure((0, 1, 0, 1), t.Q(1, 10))
        self.assertEqual(x[:2], y[:2])
        self.assertNotEqual(x, y)

    def test_total(self):
        self.assertEqual(len(set(t.weights(4))), 35)
