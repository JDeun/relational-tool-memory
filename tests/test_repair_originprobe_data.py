import unittest

import numpy as np
from rtm_repair_originprobe_data import challenge


class Panel(unittest.TestCase):
    def test_assignments_and_history(self):
        old = {
            "example": np.array(["old"]),
            "historyExample": np.array(["history"]),
            "beta": np.arange(20),
            "general": np.arange(24),
        }
        result = challenge(old)
        np.testing.assert_array_equal(result["beta"], old["beta"])
        idx = result["index"]
        np.testing.assert_array_equal(
            np.unique(idx, axis=0, return_counts=True)[1], np.full(32, 4)
        )
        np.testing.assert_array_equal(
            np.sort(result["order"], axis=1),
            4 * (2 * idx[:, 0] + idx[:, 1])[:, None] + np.arange(4),
        )
        self.assertEqual(result["gram"].shape, (16, 4, 4, 4))
        self.assertEqual(result["cross"].shape, (128, 4, 4))
        with self.assertRaisesRegex(ValueError, "Repeated"):
            challenge(result)
