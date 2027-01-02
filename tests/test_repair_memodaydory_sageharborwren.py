import unittest

import rtm_repair_memodaydory_sageharborwren as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(380166001, 380166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        x = own.np.ones((8, 6))
        model = own.Selector()
        model.fit(x, own.np.zeros((2, 8, 4)))
        self.assertEqual(model.predict(x[0]), [[0.0] * 4] * 2)
        data = [
            [2, 0.1, [0.1, 0, 0], [0, 0.3, 0], 0.1],
            [3, 1.0, [0, 1, 0], [1, 0, 0], None],
        ]
        f = own.prefix(data, [[0.3, 0.5], [0.6, 0.0]])
        self.assertEqual(f, own.prefix(data[:1], [[0.3, 0.5]]))
        self.assertEqual(f[1][-1], 1.0)
