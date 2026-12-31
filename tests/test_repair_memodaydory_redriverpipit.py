import unittest

import rtm_repair_memodaydory_redriverpipit as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(378366001, 378366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        train = own.np.zeros((16, 15, 4))
        train[:8, -1, 0] = 0.25
        train[8:, -1, 0] = 0.5
        out = own.Conditional()
        d = out.fit(train)
        self.assertAlmostEqual(d["folds"][0][0], 0.5)
        self.assertAlmostEqual(d["folds"][1][0], 0.25)
        self.assertEqual(d["targets"][0], [0.25] * 14)
        self.assertAlmostEqual(out.threshold(2, train[0, :1]), 0.375)
        self.assertEqual(out.threshold(16, train[0]), 0.0)
        self.assertEqual(
            own.features([[0.25, 0.5], [0.125, 0.5]]).tolist(), [0.125, -0.125, 1.0]
        )
