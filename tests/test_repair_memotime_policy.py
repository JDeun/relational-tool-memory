import unittest

import numpy as np
import rtm_repair_memotime_policy as p
from test_repair_memoskip_policy import example


class TimingTest(unittest.TestCase):
    def test_invariance(self):
        p.torch.set_num_threads(1)
        x = np.random.default_rng(454).normal(size=(32, 3, 2, 12))
        np.testing.assert_array_equal(p.reversal(x), 0)

    def test_exchange(self):
        x = p.actions(example())
        self.assertEqual(x.shape, (2, 7, 32, 8, 2, 2, 5))
        np.testing.assert_array_equal(x[..., 0, 0], x[..., 1, 0])
        np.testing.assert_array_equal(x[..., 0, 1], x[..., 1, 2])
        np.testing.assert_array_equal(x[..., 0, 4], -x[..., 1, 4])

    def test_opposed(self):
        z = example()
        z["margin"][..., 6, :] = 0.6
        z["margin"][..., 2, :] = 0.9
        z["paths"] = p.choose(z["margin"])
        x = p.actions(z)
        np.testing.assert_array_equal(x[..., 3], x[..., 0])
        np.testing.assert_array_equal(x[..., 1, 4], 1)
