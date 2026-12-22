import unittest

import numpy as np
import rtm_repair_memocap_policy as p


def sample():
    rng = np.random.default_rng(7515)
    d = p.src.sources()
    d["runs"] = np.tile(["(1,)", "two", "three"], (32, 3, 1))
    x = {
        "gates": rng.integers(0, 2, (2, 32, 2, 2, 2, 4)).astype(bool),
        "paths": rng.integers(-1, 2, (2, 32, 2, 2, 2, 2, 2, 16), dtype=np.int8),
    }
    return d, x


class SurfaceTest(unittest.TestCase):
    def test_visible(self):
        d, x = sample()
        z = p.policy(d, x)
        np.testing.assert_array_equal(z["mention"][:8, :, 0], 0)
        np.testing.assert_array_equal(z["mention"][8:16, :, 0], 1)
        np.testing.assert_array_equal(z["copy"][:, 1], -1)
        d["runs"][1, 2, 2] = "two"
        with self.assertRaises(ValueError):
            p.policy(d, x)

    def test_unknown(self):
        d, x = sample()
        d["instructions"][3, 0, 0] = "a"
        with self.assertRaises(ValueError):
            p.policy(d, x)
