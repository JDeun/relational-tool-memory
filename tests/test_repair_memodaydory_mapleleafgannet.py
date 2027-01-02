import unittest

import rtm_repair_memodaydory_mapleleafgannet as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(392566001, 392566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        plans = own.Four().options()
        self.assertEqual(len(set(plans)), 20)
        self.assertEqual(plans[0], (0, 1, 1, 2, 2, 2, 3, 3, 3))
        self.assertEqual(plans[-1], (1, 0, 1, 2, 3, 3, 3, 2, 2))
        for plan in plans:
            self.assertEqual([plan.count(j) for j in range(4)], [1, 2, 3, 3])
