import unittest

import rtm_repair_memodaydory_cedarplainpitta as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(376166001, 376166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        q = own.np.array([0.5, 0.5, 0, 0, 0, 0])
        pair = own.np.array([[0.5, 0, 0, 0, 0, 0], [0, 0.5, 0, 0, 0, 0]])
        self.assertAlmostEqual(own.value(q, pair), 1.75)
        self.assertAlmostEqual(own.value(q, own.np.stack([q, q]) * 0.5), 0.0)
        self.assertAlmostEqual(own.value(q, own.np.stack([q, q * 0.0])), 0.0)
        self.assertEqual(own.first_best([0.0, 1.0e-13, 0.0]), 0)
