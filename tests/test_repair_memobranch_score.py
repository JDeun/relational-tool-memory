import unittest

import numpy as np
import rtm_repair_memobranch_score as s
from rtm_repair_memobranch_recount import recount
from test_repair_memobranch_policy import fake


class PairedTest(unittest.TestCase):
    def test_random(self):
        z = s.p.policy(*fake())
        a = s.evaluate(z)
        for k, v in recount(z).items():
            np.testing.assert_array_equal(v, a[k])
        np.testing.assert_array_equal(a["totals"].sum(1), a["accuracy"] * 1024)

    def test_match(self):
        z = s.p.policy(*fake())
        z["gates"][...] = False
        z["gates"][..., 0] = np.eye(2, dtype=bool)
        z["votes"][...] = 0
        z["paths"][...] = 0
        z["paths"][..., 0] = [1, -1]
        r = s.evaluate(z)
        self.assertTrue(r["sourceValid"].all())
        self.assertTrue((r["adjusted"] == 1).all())
        self.assertTrue((r["different"] == 512).all())
        self.assertTrue((r["function"][:, 0] == 1).all())
        self.assertFalse(r["unique"].any())

    def test_corruption(self):
        z = s.p.policy(*fake())
        z["votes"][0, 0, ...] = 3
        with self.assertRaises(ValueError):
            s.evaluate(z)
