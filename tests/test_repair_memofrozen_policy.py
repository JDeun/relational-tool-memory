import unittest

import numpy as np
import rtm_repair_memofrozen_policy as p
from test_repair_memobranch_policy import fake


def panel():
    d, r = fake()
    d.update(
        p.src.sources(),
        slope=np.ones((2, 2)),
        runs=np.tile(["x", "a", "b"], (32, 3, 1)),
    )
    for item in r:
        del item["color"], item["function"]
    return d, r


class FrozenPolicyTest(unittest.TestCase):
    def test_no_use(self):
        d, r = panel()
        d["slope"][:] = 0
        a = p.policy(d, r)
        self.assertFalse(a["use"].any())
        self.assertTrue((a["votes"][..., 0, :, :] == 1).all())
        self.assertTrue((a["votes"][..., 1, :, :] == -1).all())

    def test_cut(self):
        t = np.full((2, 32, 2, 2), np.log(2.0) - 0.00001)
        t[1] += 0.00002
        heads = np.tile([1, -1], (32, 2, 1))
        prob, follow, use = p.routing(t, heads, np.ones((2, 2)))
        self.assertFalse(use[0].any())
        self.assertTrue((use[1] == follow[1]).all())
        self.assertTrue((use[1].sum(2) == 1).all())
        self.assertTrue(np.allclose(prob.sum(3), 1))

    def test_reject(self):
        d, r = panel()
        d["runs"][0, 2, 2] = "a"
        with self.assertRaises(ValueError):
            p.policy(d, r)
        d, r = panel()
        r[0]["ordinaryError"][4] = 1e-9
        with self.assertRaises(ValueError):
            p.policy(d, r)
