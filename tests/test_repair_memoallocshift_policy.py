import unittest

import numpy as np
import rtm_repair_memoallocshift_policy as p


def fixture():
    m = np.zeros((2, 4, 1024, 36))
    m[:, :, ::32, 0] = 0.8
    return {"margins": m}, {
        "bounds": np.tile([0.1, 0.8, 0.9], (2, 3, 1)),
        "values": np.tile([0.1, 0.2, 0.7, 0.8], (2, 3, 1)),
    }


class TestLock(unittest.TestCase):
    def test_prior(self):
        r, f = fixture()
        z = p.policy(r, f)
        self.assertEqual(z["order"][0, 0, 0], 1)
        self.assertEqual(z["orders"][2, 0, 0, 0, 0, 4], 1)
        self.assertEqual(z["orders"][4, 0, 0, 0, 0, 4], -1)

    def test_unordered(self):
        r, f = fixture()
        f["bounds"][0, 0, 1] = 1
        with self.assertRaises(ValueError):
            p.policy(r, f)
