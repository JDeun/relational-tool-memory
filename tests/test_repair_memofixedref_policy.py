import unittest

import numpy as np
import rtm_repair_memofixedref_policy as p


class TestReference(unittest.TestCase):
    def test_orientation(self):
        t = np.zeros((4, 1024, 2, 3))
        t[..., 0, 0] = 1
        t[..., 1, 0] = 1
        k = np.zeros((3, 3))
        k[0, 1] = 1
        x = p.mimic(t, k, np.full(3, 0.25))
        np.testing.assert_array_equal(x[..., 1], 0)
        np.testing.assert_allclose(x[..., 0], 0.125)

    def test_mask(self):
        r = {
            "signals": np.zeros((4, 1024, 2, 6)),
            "contextSignal": np.zeros((4, 3, 1024, 2, 3)),
            "frozen_internal_direction": np.zeros((6, 7)),
        }
        model = {
            "anchored": np.zeros((4, 2, 2, 4, 1024, 2)),
            "neutral": np.zeros((4, 2, 4, 1024, 2)),
            "replayError": np.zeros(2),
            "offError": np.zeros(1),
            "reference": np.zeros(7),
        }
        model["anchored"][:, :, :, 0, :, 0] = 4
        args = (r, np.eye(3), model, np.full(3, 0.25), np.zeros((4, 1024, 2)))
        np.testing.assert_array_equal(p.reader(*args)[..., :2], 1)
        model["anchored"][1, 0, 0, 0, 1, 0] = 9
        with self.assertRaises(AssertionError):
            p.reader(*args)
