import unittest

import rtm_repair_memodaydory_greyvalleywren as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(350366001, 350366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        import numpy as np

        self.assertEqual(own.pair((1, 0, 1)), (0, 2))
        self.assertEqual(own.pair((1, 0, 0)), (1, 2))
        v = np.array([[-1.0, 0.1, 0.4], [-2.0, 0.2, 0.5]])
        self.assertEqual(own.decide("trust", v), 0)
        self.assertEqual(own.decide("expected", v), 1)
        self.assertEqual(own.decide("hit", v), 1)
        self.assertEqual(own.decide("same", v), 1)
