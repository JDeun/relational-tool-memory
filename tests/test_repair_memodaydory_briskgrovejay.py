import unittest

import rtm_repair_memodaydory_briskgrovejay as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(348766001, 348766002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        import numpy as np

        p = np.full(4, 0.25)
        after = np.array([0.5, 0.25, 0.25, 0.0])
        y = np.eye(4)
        self.assertGreater(own.reduction(p, after, y[0]), 0.0)
        self.assertLess(own.reduction(p, after, y[3]), 0.0)
        self.assertAlmostEqual(own.reduction(p, after, after), 0.125)
        self.assertAlmostEqual(own.reduction(p, p, y[0]), 0.0)
