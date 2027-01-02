import unittest

import numpy as np
import rtm_repair_memotransfercheck_policy as p


class Frozen(unittest.TestCase):
    def test_allocations(self):
        w = np.zeros((3, 2, 14))
        w[0, :, 0] = [1, -1]
        w[1, :, 0] = [0, 1]
        w[2, :, 0] = [-1, 0]
        d = {
            "weights": w,
            "profiles": p.src.TRUST,
            "testKey": np.zeros((64, 2, 2, 2, 2, 3, 19)),
            "runs": np.zeros((64, 3, 3), int),
        }
        m = np.zeros((2, 3, 64, 2, 2, 2, 17))
        x = {"margins": m, "vote": np.sign(m), "coef": np.zeros(171)}
        a = p.allocate(d, x)
        for model, row in enumerate(([2, 1, 1, 0, 0, 1], [1, 1, 1, 2, 0, 1])):
            np.testing.assert_array_equal(
                a["choice"][model], np.broadcast_to(row, a["choice"][model].shape)
            )
        w[0, 1, 13] = 1
        with self.assertRaises(ValueError):
            p.allocate(d, x)

    def test_guard(self):
        archive = {"internal_" + str(k): np.zeros(3) for k in range(31)}
        with self.assertRaises(ValueError):
            p.fixed({"loss": 1}, archive)
        with self.assertRaises(AssertionError):
            p.fixed({k: v + 1 for k, v in archive.items()}, archive)
