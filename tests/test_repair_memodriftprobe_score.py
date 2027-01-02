import unittest

import numpy as np
from rtm_repair_memodriftprobe_policy import generate


class TestTruth(unittest.TestCase):
    def test_repeat(self):
        a = generate(405)
        for x, y in zip(a, generate(405), strict=True):
            np.testing.assert_array_equal(x, y)
        initial, truth, regime, noise = generate(405, refresh=0, uniform=0, error=0)
        np.testing.assert_array_equal(
            truth[:, 1::2], np.tile(initial[:, None], (1, 12))
        )
        np.testing.assert_array_equal(truth[:, ::2], initial[:, None] ^ regime[:, ::2])
        self.assertFalse(noise.any())
