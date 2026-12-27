import unittest

import rtm_repair_memodaydory_dipperbird as d


class Sign(unittest.TestCase):
    def test_even(self):
        a, b = d.twins(d.s.P[0], d.s.L[-2], d.s.E[0], (2,))
        self.assertEqual(a, b)
        c, f = d.twins(d.s.P[0], d.s.L[-2], d.s.E[0], (1,))
        self.assertNotEqual(c, f)
