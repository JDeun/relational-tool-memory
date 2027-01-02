import unittest

import numpy as np
import rtm_repair_memowitness_verify as v


class Verify(unittest.TestCase):
    def test_bad_preference(self):
        runs = np.tile(
            [["(2,3,5)", "10", "55"], ["(4,7,13)", "24", "24"], ["?", "a", "b"]],
            (64, 1, 1),
        )
        w = v.p.compare(runs)
        with self.assertRaises(AssertionError):
            v.verify(runs, {"witness": w, "choice": ~v.p.decisions(w)}, {})
