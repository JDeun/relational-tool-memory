import unittest

import numpy as np
import rtm_repair_breakpoint_verify as v


class Rebuild(unittest.TestCase):
    def test_random(self):
        a = np.random.default_rng(7320).random((7, 4, 2, 2, 85))
        v.compare(v.independent(a), v.s.summarize(a))

    def test_equal(self):
        a = np.full((7, 4, 2, 2, 85), 0.5)
        v.compare(v.independent(a), v.s.summarize(a))

    def test_reverse(self):
        a = np.full((7, 4, 2, 2, 85), 0.5)
        a[:, 0, 1, :, 2] = 0.6
        a[:, 1:, 1, :, 2] = 0.2
        result = v.independent(a)
        np.testing.assert_allclose(result["root"], 0.75)
        v.compare(result, v.s.summarize(a))
