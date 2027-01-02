import unittest

import numpy as np
from rtm_repair_memofixedmix_score import evaluate


class Scores(unittest.TestCase):
    def test_sign_bounds_and_preservation(self):
        base = np.ones((2, 3, 64, 2, 2, 2, 15), np.int8)
        flip = np.ones((*base.shape[:-1], 2, 3, 15), np.int8)
        base[..., -1] = -1
        raw = [{"control": np.zeros((2, 3, 3, 2, 120, 4))} for i in range(2)]
        raw[0]["control"][0, 0, 1, 0, :7, 3] = 1
        y = evaluate({"base": base, "flip": flip}, raw)
        np.testing.assert_array_equal(y["preserved"], [False, True])
        self.assertTrue(y["impossible"].all())
        self.assertTrue((y["switch"][:, -1] > 0.5).all())
        self.assertFalse(y["promote"].any())
        np.testing.assert_allclose(y["summary"], 0.5, atol=1e-12, rtol=0)
