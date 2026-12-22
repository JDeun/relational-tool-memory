import unittest

import numpy as np
import rtm_repair_memoriskvalue_policy as p


def example():
    v = np.tile(p.target()[None, :, :, None], (2, 1, 1, 20))
    return {"vote": v, "margins": v.astype(float)}


class AuditValue(unittest.TestCase):
    def test_unknown(self):
        a = example()
        z = p.policy(a, a, {"margins": a["margins"]})
        self.assertEqual(z["orders"].shape, (5, 2, 24576, 2, 3, 5))
        np.testing.assert_array_equal(z["bounds"], 1)
        np.testing.assert_array_equal(z["values"], 1)
        np.testing.assert_array_equal(z["orders"][0], 0)
        np.testing.assert_array_equal(z["orders"][1:, 0, ..., [2, 4]], -1)
        np.testing.assert_array_equal(z["orders"][1:, 1, ..., [2, 4]], 1)

    def test_inverse(self):
        a = example()
        a["vote"] *= -1
        a["margins"][:] = np.arange(1024)[None, None, :, None]
        bounds, v = p.fit(a, a)
        np.testing.assert_array_equal(v, -1)
        np.testing.assert_array_equal(bounds[0, 0], [255.5, 511.5, 767.5])
        a["margins"][0, 0, 0, 12] = np.inf
        with self.assertRaises(ValueError):
            p.fit(a, a)

    def test_conflict(self):
        x = np.array([2.0, 1.0])[:, None, None, None]
        np.testing.assert_array_equal(
            p.priority(x, x * 0.3, [20, 30]).ravel(), [0, 1, -1, 1, 1]
        )
