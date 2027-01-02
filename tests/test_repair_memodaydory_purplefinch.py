import unittest

import rtm_repair_memodaydory_purplefinch as p


class Plan(unittest.TestCase):
    def test_prior(self):
        self.assertEqual(len(p.WORLDS), 12)
        self.assertEqual(p.row(0)["plan"][0], "9/16")

    def test_independent(self):
        s = p.update(p.START, 2, -1)
        self.assertEqual(p.signs(s, 2, 0, "separate"), (-1, 1))
        self.assertEqual(sum(p.weights(s)), 21)
