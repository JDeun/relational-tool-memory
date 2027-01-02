import unittest

import rtm_repair_memodaydory_snoworchidjay as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(350566001, 350566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        import numpy as np

        scores = np.array([[-0.3, 0.2, 0.4], [-0.2, 0.1, 0.5]])
        rule = own.Repeated()
        self.assertEqual(rule.times, (2, 8, 14))
        for t in rule.times:
            self.assertEqual(rule.action("trust", scores, t), 1)
            self.assertEqual(rule.action("external", scores, t), 1)
            self.assertEqual(rule.action("expected", scores, t), 0)
