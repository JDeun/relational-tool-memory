import unittest

import numpy as np
import rtm_carry_online_budget_midrank_blocks as run


class TestBlocks(unittest.TestCase):
    def test_deletion_and_pairing(self):
        x = np.random.default_rng(13).normal(size=(2, 4, 4, 2, 3, 2, 4))
        x[:, :, :, 1] = x[:, :, :, 0]
        _, s = run.stats(x, 100)
        for v in s.values():
            np.testing.assert_array_equal(v[:, 0], v[:, 1])
        for axis, name in ((1, "dropRepeat"), (2, "dropFamily")):
            ref = np.min(
                [np.delete(x, j, axis=axis).mean((1, 2)) for j in range(4)], axis=0
            )
            np.testing.assert_allclose(ref, s[name], atol=1e-14)

    def test_no_repeat_variability(self):
        x = np.ones((2, 4, 4, 2, 3, 2, 4))
        x[:, :, 0] = 0.13
        _, s = run.stats(x, 100)
        self.assertFalse(s["valid"].any())
