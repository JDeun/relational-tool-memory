import unittest

import numpy as np
import rtm_repair_memodaydory_frostpetrel as f


class Relay(unittest.TestCase):
    def test_do(self):
        k = np.arange(3)
        np.testing.assert_array_equal(
            f.clamp(k, -1, 1, np.zeros(3), -1), [[-1, 1], [-1, 1], [-1, -1]]
        )

    def test_deadline(self):
        d = f.draw(np.random.default_rng(81599001), 18, 5)
        self.assertFalse(f.observe(d, np.arange(18) % 8, 0).any())
        f.check(d, 0.5)
