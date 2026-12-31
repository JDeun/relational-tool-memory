import unittest

import rtm_repair_memodaydory_mintshoreswift as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(350766001, 350766002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        import numpy as np

        design = own.Repeated()
        m = np.array([[0.0, 0.05, 0.6, -0.1, 0.1], [0.01, 0.04, 0.5, 0.0, 0.05]])
        self.assertEqual(design.action("trust", m, 2), 1)
        self.assertEqual(design.action("joint", m, 2), 0)
        m[:, 3] = 0
        self.assertEqual(design.action("trust", m, 8), 0)
        array = np.zeros((2, 2, 4))
        array[0, 0, 0] = array[1, 1, 1] = 1.0
        self.assertEqual(own.gains(array, 0.5), [0.0, 0.5])
        self.assertEqual(own.gains(array, 1.0), [0.0, 0.0])
        self.assertEqual(own.best(np.array([0.5 - 1e-13, 0.5 + 1e-13, 0.0, 0.0])), 0)
