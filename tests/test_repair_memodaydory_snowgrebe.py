import unittest

import rtm_repair_memodaydory_snowgrebe as t


class Intervene(unittest.TestCase):
    def test_physical(self):
        self.assertEqual(t.read(47, -2, 1)[0], (45, 45, 47, 45))
        self.assertEqual(t.recover(81, 81, 80), (80, 1, 0))

    def test_hold(self):
        self.assertEqual(t.policy((0, 2), ())[0][1], "hold")

    def test_prior(self):
        self.assertEqual(len(t.groups(())), 1)
