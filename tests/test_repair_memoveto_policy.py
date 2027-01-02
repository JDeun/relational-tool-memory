import unittest

import numpy as np
import rtm_repair_memoveto_policy as p
from test_repair_memoaudit_policy import example


class SwitchTest(unittest.TestCase):
    def test_opposed(self):
        x = example()
        v = x["paths"]
        v.fill(0)
        v[..., 1, 5] = 1
        v[..., 2, 5] = -1
        z = p.actions(x)
        np.testing.assert_array_equal(z["paths"][..., 1, 0], 1)
        np.testing.assert_array_equal(z["paths"][..., 1, 7], -1)
        v[..., 2, 5] = 0
        np.testing.assert_array_equal(p.actions(x)["paths"][..., 0], 0)

    def test_no_mark(self):
        x = example()
        z = p.actions(x)
        for i in (0, 3, 7):
            np.testing.assert_array_equal(z["paths"][..., 0, i], x["paths"][..., 0, 0])

    def test_reverse(self):
        x = example()
        z = p.actions(x)
        np.testing.assert_array_equal(z["opposite"][..., 1], x["paths"][..., 2, 0])
        np.testing.assert_array_equal(
            z["paths"][..., 0], z["paths"][..., 7][..., [0, 2, 1]]
        )
