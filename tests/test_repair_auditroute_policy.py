import unittest

import numpy as np
import rtm_repair_auditroute_policy as p


class Connection(unittest.TestCase):
    def setUp(self):
        self.index = np.repeat(np.arange(8), 16)[:, None]
        self.tickets = np.arange(128)[::-1]
        self.f = {
            "inside": np.ones((2, 128, 4, 2, 2), int),
            "direct": -np.ones((128, 4, 2, 2), int),
            "off": np.ones((2, 128), int),
            "passed": np.ones(2, bool),
        }
        self.z = {
            "votes": np.ones((2, 128, 2, 2, 6), int),
            "passed": np.array([1, 0], bool),
        }
        self.z["votes"][:, :, :, 1] *= -1

    def test_trigger(self):
        self.f["inside"][0, 127, 0, 1, 1] = -1
        d = p.connect(self.tickets, self.index, self.f, self.z)
        self.assertEqual(d["answers"].shape, (2, 128, 2, 2, 2, 3, 6))
        np.testing.assert_array_equal(d["answers"][..., 0], d["keys"])
        self.assertEqual(d["answers"][0, 0, 0, 1, 1, 0, 0], -1)
        self.assertEqual(d["passed"].tolist(), [True, False])

    def test_reject_reuse(self):
        self.tickets[0] = self.tickets[1]
        with self.assertRaises(ValueError):
            p.connect(self.tickets, self.index, self.f, self.z)

    def test_no_decision(self):
        self.f["off"][1, 30] = 0
        with self.assertRaises(ValueError):
            p.connect(self.tickets, self.index, self.f, self.z)
