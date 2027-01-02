import unittest

import numpy as np
import rtm_repair_apibalance_policy as p


class Quota(unittest.TestCase):
    def test_tie(self):
        f = p.prior.assign()
        f["margin"] = np.zeros((2, 2, 16, 32))
        f["low"] = p.prior.choose(f["margin"], f["tie"])
        z = p.schedule(f)
        np.testing.assert_equal(z["counts"].sum(-1), 8)
        for i in (0, 1):
            np.testing.assert_equal((z["selected"] & (z["language"] == i)).sum(-1), 4)

    def test_unbalanced(self):
        with self.assertRaises(ValueError):
            p.schedule({"event": np.zeros((16, 32), int)})
