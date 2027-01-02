import unittest

import rtm_repair_memodaydory_pinefieldmyna as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(350166001, 350166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        import numpy as np

        tied = np.array([[0.0, 0.2, 0.6], [0.0, 0.1, 0.7], [0.0, 0.3, 0.7]])
        self.assertEqual(own.question(tied), -1)
        self.assertEqual(own.question(tied, True), 1)
        z = np.zeros((2, 2, 4))
        z[0, 0, 0] = 0.5
        z[0, 1, 1] = 0.5
        z[1, 0, 1] = 0.5
        z[1, 1, 0] = 0.5
        v, p, g = own.scores(z, 0.9)
        self.assertLess(v[0], 0)
        self.assertGreater(v[1], 0)
        self.assertAlmostEqual(0.9 * g[0] + 0.1 * g[1], v[1])
        self.assertAlmostEqual(p.sum(), 1.0)
