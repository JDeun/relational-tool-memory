import unittest

import rtm_repair_memodaydory_goldentideowl as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(378566001, 378566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        self.assertAlmostEqual(own.trust(0.5, [[0.5, 0.0], [0.0, 0.5]]), 0.25)
        self.assertAlmostEqual(own.trust(0.5, [[0.25, 0.25], [0.25, 0.25]]), 0.0)
        self.assertAlmostEqual(own.trust(0.5, [[0.5, 0.5], [0.0, 0.0]]), 0.0)
        self.assertEqual(own.protect([0.4, 0.2, 0.3], 1, [0.09, 0.2, 0.1]), 2)
        self.assertEqual(own.protect([0.4, 0.2, 0.2], 1, [0.09, 0.2, 0.1]), 1)
        self.assertEqual(own.protect([0.4, 0.2, 0.3], 1, [0.0, 0.0, 0.0]), 0)
