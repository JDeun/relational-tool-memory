import unittest

import rtm_repair_memodaydory_flowervalleykite as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(346566001, 346566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        import numpy as np

        record = {"menus": [[0.1, 0.4, 0.35], [0.2, 0.4, 0.34], [0.2, 0.3, 0.4]]}
        self.assertEqual(own.pick(record, [2, 1, 0]), 2)
        self.assertEqual(own.pick(record, [1, 2, 0]), 0)
        self.assertEqual(own.pick(record, [0, 1]), 1)
        base = np.array([0.25] * 4)
        out = own.separate(np.array([base * 2, base * 0]), np.array([2.0, 0.0]), base)
        self.assertTrue(np.array_equal(out, np.stack([base, base])))
