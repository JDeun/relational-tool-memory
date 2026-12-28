import unittest

import rtm_repair_memodaydory_fogmartin as t


class Marginal(unittest.TestCase):
    def test_pairs(self):
        m = t.marginal(t.distribution(*t.B), 2)
        self.assertEqual(sum(m.values()), 1)
        self.assertEqual(sum(v * a * b for (_, a, b), v in m.items()), t.Q(109, 200))
