import unittest

import numpy as np
import rtm_repair_memointentcheck_score as prior
import rtm_repair_memointentvalue_score as s


class Value(unittest.TestCase):
    def test_move(self):
        v = np.zeros((2, 4, 1024, 2, 8), np.int8)
        v[:, :, :, 1, :] = s.labels()[None, :, :, 1, None]
        d = {"vote": v}
        ref = {"vote": np.zeros((2, 4, 1024, 37), np.int8)}
        m = {"vote": np.zeros((2, 64, 2, 2, 6), np.int8)}
        order = {"order": np.ones((2, 64, 2, 2, 2, 6), np.int8)}
        before = prior.evaluate(ref, d, m, order)
        z = s.p.policy(d, order)
        y = s.evaluate(ref, d, m, z, before)
        np.testing.assert_array_equal(
            y["overall"][0, 1, 0, 2, 0], [0.75, 0.5, 0.75, 0.5]
        )
        np.testing.assert_array_equal(y["gain"][:, 2], 0.25)
        self.assertTrue(y["keep"].all())
        self.assertFalse(y["superior"].any())
