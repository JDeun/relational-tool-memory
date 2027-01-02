import unittest

import numpy as np
from rtm_repair_memowitnesshold_score import evaluate


class Controls(unittest.TestCase):
    def test_controls(self):
        x = {
            "base": np.ones((2, 3, 64, 2, 2, 2, 18), np.int8),
            "flip": np.ones((2, 3, 64, 2, 2, 2, 2, 3, 18), np.int8),
        }
        raw = [{"control": np.zeros((2, 3, 3, 2, 120, 4))} for _ in range(2)]
        raw[1]["control"][0, 0, 0, 0, :7, 3] = 1
        y = evaluate(x, raw)
        np.testing.assert_array_equal(y["preserved"], [True, False])
        np.testing.assert_array_equal(y["adjusted"], 1)
        self.assertFalse(y["internal"].any())
