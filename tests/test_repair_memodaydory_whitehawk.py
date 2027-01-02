import unittest

import rtm_repair_memodaydory_whitehawk as e


class Delay(unittest.TestCase):
    def test_one(self):
        t = e.study(1)
        self.assertEqual(t[2]["pair"], "9/16")
        self.assertEqual(t[-1]["pair"], "7/16")

    def test_snapshot(self):
        x = e.policy((0, 1, 1), 4)
        y = e.policy((0, 1, 1), 5)
        self.assertEqual(x[2:], y[2:])
        self.assertEqual(x[0], x[1])
