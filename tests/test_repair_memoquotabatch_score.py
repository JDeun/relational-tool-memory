import unittest

import numpy as np
from rtm_repair_memoquotabatch_score import compare


class PairedGate(unittest.TestCase):
    def test_thresholds(self):
        x = {"summary": np.full((2, 10, 2), 0.85), "pass": np.ones(2, bool)}
        old = {"summary": np.full((2, 10, 2), 0.8)}
        u = {"pass": np.ones(2, bool)}
        np.testing.assert_array_equal(compare(x, old, u)["improve"], True)
        u["pass"][0] = False
        x["summary"][1, 0, 1] -= 0.01
        np.testing.assert_array_equal(compare(x, old, u)["improve"], False)
