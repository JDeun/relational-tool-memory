import unittest

import numpy as np
import rtm_repair_memoskip_policy as p
from rtm_repair_memofeedback_policy import policy
from test_repair_memofeedback_policy import panel


def example():
    return policy(*panel())


class ActionsTest(unittest.TestCase):
    def test_abstain(self):
        x = example()
        x["margin"][..., 6, :] = 2
        x["margin"][..., 2, :] = 1
        x["paths"] = p.choose(x["margin"])
        z = p.actions(x)
        self.assertFalse(z["repeat"].any())
        np.testing.assert_array_equal(z["past"], 1)
        x["margin"][..., 2, :] = -2
        x["paths"] = p.choose(x["margin"])
        z = p.actions(x)
        self.assertTrue(z["repeat"].all())
        np.testing.assert_array_equal(z["past"], 0.5)
        np.testing.assert_array_equal(z["single"], -1)

    def test_unrevealed_response(self):
        x = example()
        a = p.actions(x)
        x["margin"][..., 1, 6, :] = 100
        x["paths"] = p.choose(x["margin"])
        b = p.actions(x)
        for k in ("repeat", "past"):
            np.testing.assert_array_equal(a[k][..., 0, :], b[k][..., 0, :])

    def test_no_target(self):
        self.assertEqual(p.rerun().shape, (32, 2, 3))
