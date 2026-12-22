import unittest

import numpy as np
import rtm_repair_memopriority_policy as p
from rtm_repair_memocenter_policy import policy
from test_repair_memocenter_policy import panel


def example():
    d, r = panel()
    return policy(d, r), r


class ActionsTest(unittest.TestCase):
    def test_common(self):
        x, r = example()
        x["margin"][..., 6, 7] = 2
        x["margin"][..., 2, 7] = -1
        x["paths"] = p.choose(x["margin"])
        z = p.actions(x, r)
        np.testing.assert_array_equal(z["past"], 1)
        np.testing.assert_array_equal(z["weighted"][:, 7, ..., 0, :, :], 1)
        np.testing.assert_array_equal(z["weighted"][:, 7, ..., 1, :, :], -1)
        x["margin"][..., 2, 7] = -2
        x["paths"] = p.choose(x["margin"])
        np.testing.assert_array_equal(p.actions(x, r)["past"], 0.5)

    def test_future(self):
        x, r = example()
        a = p.actions(x, r)
        x["margin"][..., 1, 6, :] = 100
        x["paths"] = p.choose(x["margin"])
        b = p.actions(x, r)
        np.testing.assert_array_equal(a["past"][..., 0, :], b["past"][..., 0, :])

    def test_world_and_input(self):
        x, r = example()
        r[0]["priority"].fill(0)
        r[0]["priority"][1, 1, 0, 3, ::2, 0] = 2
        z = p.actions(x, r)
        np.testing.assert_array_equal(z["weighted"][0, 3, ..., 1, 0, 1], 1)
        self.assertEqual(z["weighted"][0, 3].sum(), 256)

    def test_no_target(self):
        self.assertEqual(p.rerun().shape, (32, 2, 3))
