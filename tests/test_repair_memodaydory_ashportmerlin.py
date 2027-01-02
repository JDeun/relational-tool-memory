import unittest

import rtm_repair_memodaydory_ashportmerlin as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(346766001, 346766002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        import numpy as np

        x = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
        w, s = own.ridge(x, x[:, 0])
        self.assertEqual(s[1], 0.0)
        self.assertEqual(w[1], 0.0)
        self.assertAlmostEqual(w[0], 1 / 1.1)
        table = {"menus": [[0, 0.2], [0, 0.6], [0, 0.4]]}
        self.assertEqual(own.choose(table, np.zeros(3)), 1)
        self.assertEqual(own.choose(table, np.array([0.4, 0.1, 0.4])), 2)
