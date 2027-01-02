import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_skylight as x


class TestSkylight(unittest.TestCase):
    def test_restore(self):
        for v in [Q(0), Q(1, 32), Q(1, 16)]:
            self.assertEqual(x.variance(x.restore(v)), v)
        with self.assertRaises(ValueError):
            x.restore(Q(1, 15))

    def test_ties(self):
        reward = {"none": (Q(1, 2), 0), "once": (Q(33, 64), Q(1, 32))}
        self.assertEqual(x.first(reward), 3)
        self.assertEqual(x.optimum(reward, 2)[0], "none")
        self.assertIsNone(x.first({"none": (Q(1), 0)}))

    def test_indifferent(self):
        states = x.restore(Q(1, 32))
        curve = {x.s.mean(v): (Q(3, 4), Q(3, 4), 0) for v in x.s.tree(states).values()}
        pay = x.lines(states, curve)
        self.assertEqual(pay["twice"], (Q(3, 4), Q(1, 16)))
        self.assertIsNone(x.first(pay))


if __name__ == "__main__":
    unittest.main()
