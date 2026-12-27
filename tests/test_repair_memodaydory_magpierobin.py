import unittest

import rtm_repair_memodaydory_magpierobin as s


class Copy(unittest.TestCase):
    def test_opposite(self):
        for y in (-1, 1):
            for e in (-1, 1):
                self.assertEqual(
                    s.r.weight(-1, e, y, -y, copy=True) * 2, s.r.weight(-1, e, y, -y)
                )

    def test_once(self):
        plan = s.Aware(n=1, budget=0)
        self.assertEqual(plan.stats[0] * 8, 7 * plan.den)
