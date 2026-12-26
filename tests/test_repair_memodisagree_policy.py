import unittest

import numpy as np
import rtm_repair_memodisagree_policy as p


class TestDisagreement(unittest.TestCase):
    def test_selection(self):
        a = np.tile(np.eye(2), (32, 2, 2, 1, 1))
        b = a.copy()
        b[1, :, 1] = b[1, :, 1, ::-1].copy()
        b[2, 0, 1] = 0
        b[3, 1, 1] = b[3, 1, 1, ::-1].copy()
        v = np.zeros((2, 32, 8, 4, 14), np.int8)
        z = p.policy({"testPhi": b, "oldPhi": a}, {"vote": v})
        self.assertFalse(z["route"][0].any())
        self.assertTrue(z["route"][1:4].all())
        self.assertEqual(z["double"].sum(), 4)
        np.testing.assert_array_equal(z["vote"][0, 0, 0, :, 0], [1, -1, -1, 1])
        np.testing.assert_array_equal(z["vote"][0, 1:4, :, :, 0], 0)

    def test_threshold(self):
        tiny = np.zeros((32, 2, 2, 2, 1))
        tiny[:, :, 1, 0, 0] = 1
        tiny[:, :, 0, :, 0] = 1.0e-13
        np.testing.assert_array_equal(p.view(tiny), 0)
        with self.assertRaises(ValueError):
            p.view(tiny[:2])
