import unittest

import numpy as np
import rtm_repair_memowitnesshold_policy as p


class Choices(unittest.TestCase):
    def test_split(self):
        keys = np.zeros((64, 2, 2, 2, 2, 3, 19))
        keys[:, :, 1, :, 0, :, 0] = 1
        keys[..., 1, :, :] = -keys[..., 0, :, :]
        coef = np.zeros(171)
        coef[[0, 38]] = 1
        d = {
            "testKey": keys,
            "coef": coef,
            "profiles": np.zeros((3, 2)),
            "witness": np.ones((64, 2, 2, 2, 2), int),
            "runs": np.zeros((64, 3, 3), int),
        }
        d["runs"][:, 0, 1] = 1
        shape = (3, 64, 2, 2, 2, 2)
        e = np.zeros((*shape, 2, 9))
        e[..., 1, 0] = 4
        step = np.ones((*shape, 3, 9))
        o = np.ones((*shape, 3, 3)) * 2
        b, c = p.combine(d, e, step, o)
        np.testing.assert_array_equal(
            c[0, 0, 0, 0, 0, 0, 0],
            [1, 2, 2, 2, 4, 0, 4, 0, 1, 1, 1, 1, 1, 1.25, 0.5, 2, 0, 1],
        )
        np.testing.assert_array_equal(c[0, 0, 0, 0, 0, 1, 0], b[0, 0, 0, 0, 0])
        np.testing.assert_array_equal(c[0, 0, 0, 0, 0, 0, :, 5], [0, 0, 4])
