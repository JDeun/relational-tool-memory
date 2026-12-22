import unittest

import numpy as np
import rtm_repair_memoflat_policy as p


def sample():
    return [
        {
            "scale": np.broadcast_to(row, (7, 4, 2, 1024, 2)).copy(),
            "channels": np.ones((2, 7, 1024, 4)),
        }
        for row in p.FIXED
    ]


class FixedPairTest(unittest.TestCase):
    def test_no_tolerance(self):
        r = sample()
        r[1]["scale"][3, 0, 1, 7, 0] = 1e-18
        z = p.policy(r)
        self.assertEqual(z["status"][1, 3, 1, 7], 2)
        r[1]["channels"][1, 3, 7, 1] = 0
        y = p.policy(r)
        self.assertEqual(y["status"].sum(), 1)

    def test_invalid(self):
        r = sample()
        r[0]["scale"][0, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            p.policy(r)
