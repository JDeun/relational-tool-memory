import unittest

import numpy as np
import rtm_repair_memoprecisezero_score as s


class TestCeiling(unittest.TestCase):
    def test_ambiguous(self):
        self.assertEqual(
            s.ceiling(np.array([0, 1, 0, 0, 0, 2]), np.arange(6) % 2), (4, 5)
        )

    def test_tie(self):
        x = {
            "blank": np.ones((2, 256), bool),
            "classes": np.zeros((2, 256), int),
            "diag": np.zeros((2, 18, 13)),
            "norm": np.ones((2, 36)),
            "index": np.arange(18) * 8,
        }
        y = s.evaluate({"vote": np.zeros((2, 64, 2, 2, 2, 17))}, x)
        np.testing.assert_array_equal(y["diagnostic"], 9)
        np.testing.assert_array_equal(y["correct"][:, 0], 128)
        np.testing.assert_array_equal(y["rescue"], False)
