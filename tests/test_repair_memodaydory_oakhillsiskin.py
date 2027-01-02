import unittest

import rtm_repair_memodaydory_oakhillsiskin as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(348166001, 348166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        import numpy as np

        table = {"menus": [[0.1, 0.2], [0.1, 0.7], [0.1, 0.8]]}
        self.assertEqual(own.decide(table, np.zeros(3)), -1)
        self.assertEqual(own.decide(table, np.array([-1.0, 1e-12, -0.2])), -1)
        self.assertEqual(own.decide(table, np.array([0.2, 0.2, 0.1])), 1)
        self.assertEqual(own.threshold([0.0, 0.0, 1.0, 1.0], 1)[1], 0)
        model = own.fit_linear(
            np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]), np.full(3, -0.1)
        )
        self.assertAlmostEqual(model[0], -0.1)
        self.assertTrue(np.allclose(model[1], 0.0))
