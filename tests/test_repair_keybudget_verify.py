import unittest

import numpy as np
import rtm_repair_keybudget_verify as v


class Recheck(unittest.TestCase):
    def test_mixed(self):
        x = np.random.default_rng(7410).integers(
            -1, 2, (2, 128, 2, 2, 6), dtype=np.int8
        )
        good = np.array([False, True])
        y = v.reference(x, good, np.zeros(12))
        score = v.s.assess(
            np.array(list(np.ndindex(40, 2, 2, 2))),
            {
                "votes": x,
                "passed": good,
                "threshold": np.array([0.05, 0.01, 0.01, 0.01, 0.01]),
            },
        )
        expected = y.pop("end")
        v.compare(y, score)
        np.testing.assert_allclose(expected[:, :, 0], expected[:, :, 1])

    def test_null(self):
        y = v.reference(np.zeros((2, 128, 2, 2, 6)), np.ones(2, bool), np.ones(12))
        self.assertTrue((y["end"] == 0.5).all())
        self.assertFalse(y["valid"].any())
