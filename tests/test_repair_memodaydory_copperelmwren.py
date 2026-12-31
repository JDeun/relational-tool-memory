import unittest

import rtm_repair_memodaydory_copperelmwren as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(378166001, 378166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        clock = own.Wait()
        samples = own.np.zeros((2, 15, 4))
        samples[:, 13:, 0] = [[0.125, 0.0], [0.25, 0.5]]
        result = clock.fit(samples)
        self.assertAlmostEqual(result["values"][-1], 0.25)
        self.assertAlmostEqual(clock.threshold(15, []), 0.25)
        self.assertAlmostEqual(clock.threshold(16, []), 0.0)
        self.assertAlmostEqual(result["values"][-2], 0.25)
        self.assertEqual(own.prefer([0.2, 0.2, 0.1], 1), 1)
        self.assertEqual(own.prefer([0.2, 0.2, 0.1], 2), 0)
