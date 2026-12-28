import unittest

import numpy as np
import rtm_repair_memodaydory_tanninlark as t


class Policy(unittest.TestCase):
    def test_own(self):
        w = t.c.draw(np.random.default_rng(989811), 32)
        plan = t.plans(w, t.a.params(), np.full(8, 0.6))
        np.testing.assert_array_equal(plan["own"][-1], plan["other"][0])
        np.testing.assert_array_equal(plan["own"][:, :, -1], plan["neighbor"][:, :, 0])
        for v in plan.values():
            self.assertEqual(v.size, 32 * 8 * 4)
