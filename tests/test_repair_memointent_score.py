import unittest

import numpy as np
import rtm_repair_memointent_score as s


class Analysis(unittest.TestCase):
    def test_threshold(self):
        v = np.zeros((2, 64, 2, 2, 11), np.int8)
        v[..., 0] = [1, -1]
        single = np.zeros((2, 64, 2, 2, 2, 3))
        single[..., 0, 0] = [1, -1]
        single[..., 1, 0] = [-1, 1]
        v[:, 3, ..., 0] = 0
        raw = [{"control": np.zeros((24, 4))} for i in range(2)]
        raw[0]["control"][:, 1] = 0.03
        y = s.evaluate({"vote": v, "single": single}, raw)
        self.assertTrue(y["superior"].all())
        np.testing.assert_array_equal(y["preserved"], [False, True])
        np.testing.assert_array_equal(y["disagreement"][:, 0], 1)
        np.testing.assert_array_equal(y["single"][0, :, 0], [1, 0])
        np.testing.assert_array_equal(y["filtered"][:, 0], 1)
        v[..., 1] = v[..., 0]
        self.assertFalse(s.evaluate({"vote": v, "single": single}, raw)["keep"].any())
