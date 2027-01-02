import unittest

import numpy as np
import rtm_repair_memointentmix_score as s


class Score(unittest.TestCase):
    def test_direct_control(self):
        v = np.zeros((2, 64, 2, 2, 6), dtype=np.int8)
        v[..., 0] = [1, -1]
        self.assertTrue(s.evaluate({"vote": v})["superior"].all())
        v[..., 1] = v[..., 0]
        y = s.evaluate({"vote": v})
        self.assertTrue(y["keep"].all())
        self.assertFalse(y["superior"].any())
        np.testing.assert_array_equal(y["againstDirect"][:, 0], 1)
