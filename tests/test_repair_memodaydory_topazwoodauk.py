import unittest

import rtm_repair_memodaydory_topazwoodauk as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(376566001, 376566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        self.assertEqual(own.prefer([1.0, 0.0, 1.0], 2), 2)
        self.assertEqual(own.prefer([1.0, 0.0, 1.0], 1), 0)
        self.assertEqual(own.prefer([1.0, 1.0 - 1.0e-13, 0.0], 1), 1)
        arr = own.np.zeros((2, 6, 4))
        arr[0, 0, 1] = arr[1, 0, 2] = 0.5
        self.assertAlmostEqual(own.Answer().score(None, None, arr), 0.5)
        arr[0] = arr[1]
        self.assertAlmostEqual(own.Answer().score(None, None, arr), 0.0)
