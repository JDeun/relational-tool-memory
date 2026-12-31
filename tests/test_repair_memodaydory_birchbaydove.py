import unittest

import rtm_repair_memodaydory_birchbaydove as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(358366001, 358366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        policy = own.Policy()
        row = own.prior.np.full(14, 0.25)
        offers = [(0.0001, 0.05), (0.0025, 0.01), (0.0, 0.10)]
        res = policy.choices(3, offers, row, None)
        self.assertEqual(res["memory"], 1)
        self.assertEqual(res["urgent"], 2)
        self.assertIsNone(res["original"])
        quiet = [(0.0, 0.0)] * 3
        self.assertIsNone(policy.choices(15, quiet, row, None)["memory"])
        self.assertEqual(policy.choices(16, quiet, row, None)["memory"], 0)
