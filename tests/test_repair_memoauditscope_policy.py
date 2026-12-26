import unittest

import numpy as np
from rtm_repair_memoauditscope_policy import plan, routes


class Isolation(unittest.TestCase):
    def test_one_source(self):
        x = plan(1)
        v = routes(x["inside"], ~x["outside"])
        np.testing.assert_equal(x["gate"][..., [0, 2, 3, 4]], v[..., [0, 2, 3, 4]])
        w = routes(~x["inside"], x["outside"])
        np.testing.assert_equal(x["gate"][..., 1], w[..., 1])
        ctrl = plan(0)
        np.testing.assert_equal(ctrl["gate"][..., 0], ctrl["gate"][..., 1])
