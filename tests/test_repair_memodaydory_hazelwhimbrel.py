import unittest

import numpy as np
import rtm_repair_memodaydory_hazelwhimbrel as t


class Updates(unittest.TestCase):
    def test_keep_missing(self):
        old = np.array([1.0, -2.0, 3.0])
        np.testing.assert_equal(t.policy(old, None), old)
        np.testing.assert_equal(t.policy(old, np.array([0.04, -0.04, 0.0])), old)

    def test_counterexample(self):
        old = np.array([1.0, -2.0, 3.0])
        np.testing.assert_allclose(
            t.policy(old, np.array([-0.2, -0.2, 0.1])), [-0.2, -1.4, 1.9]
        )
