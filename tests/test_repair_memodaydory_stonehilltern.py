import unittest

import rtm_repair_memodaydory_stonehilltern as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(358166001, 358166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = own.np.array([0.4, 0.6])
        posterior, gain = own.question_value(0.4, own.np.array([0.4, 0.0]), p)
        self.assertAlmostEqual(gain, 0.24)
        self.assertEqual(posterior.tolist(), [1.0, 0.0])
        _, empty = own.question_value(
            0.4, own.np.array([0.0, 0.4]), own.np.array([0.0, 1.0])
        )
        self.assertEqual(empty, 0.0)
        self.assertEqual(own.first_best([0.2, 0.2 + 1.0e-13]), 0)
