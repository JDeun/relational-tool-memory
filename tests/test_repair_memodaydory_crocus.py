import unittest

import rtm_repair_memodaydory_crocus as c


class Refit(unittest.TestCase):
    def test_direct(self):
        law = (0.25, 0.5, -0.25)
        h = [c.m.expected(law, c.m.linear((-1, 0.5), a)) for a in c.m.ARMS]
        self.assertEqual(c.direct(h), law)

    def test_even(self):
        self.assertEqual(c.direct([(2,) * 4] * 4), (0, 0, 0))
        with self.assertRaises(ValueError):
            c.combine([(0,) * 4] * 4, "1", [1, 2, 3, 4])

    def test_arm_order(self):
        self.assertEqual(c.lengths("adaptive", 2), [0, 0, 192, 0])
        got = c.combine([(0,) * 4] * 4, "023", [1, 0, 2, 0])
        self.assertEqual(got[2], (0, 0, 1, 1))
