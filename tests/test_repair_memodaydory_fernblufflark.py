import unittest

import rtm_repair_memodaydory_fernblufflark as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(376366001, 376366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        f = own.Location().score
        q = own.exp.np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
        stack = own.exp.np.stack
        self.assertEqual(f(q, stack([q, q * 0]), None), 0.0)
        self.assertEqual(f(q, stack([q, q]) / 2, None), 0.0)
        self.assertEqual(f(q, own.exp.np.diag(q)[:2], None), 1.0)
        p = own.exp.np.asarray(own.exp.MASS)
        t = p * own.exp.np.array([0.5, 0.52, 0.5, 0.5, 0.5, 0.5])
        pair = stack([t, p - t])
        self.assertAlmostEqual(own.exp.value(p, pair), 0.0)
        self.assertGreater(f(p, pair, None), 1.0e-4)
