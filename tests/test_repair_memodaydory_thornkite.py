import unittest

import rtm_repair_memodaydory_thornkite as t


class Interventions(unittest.TestCase):
    def test_mass(self):
        for p in t.P:
            for acts in ((0,), (0, 1), (0, 0)):
                self.assertEqual(sum(map(sum, t.outcomes(p, acts))), 1)
            self.assertEqual(t.hit(p, (0,)), t.hit(p, (0, 0)))

    def test_roles(self):
        self.assertEqual(t.CAUSE[1], (1, 0))
        self.assertEqual(t.kernel(1, 0, 1), t.Q(4, 5))
        self.assertEqual(t.kernel(1, 1, 1), t.Q(1, 20))
