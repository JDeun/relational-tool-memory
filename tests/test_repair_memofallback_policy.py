import unittest

import numpy as np
import rtm_repair_memofallback_policy as p


class Route(unittest.TestCase):
    def test_mask(self):
        v = np.ones((2, 32, 2, 2, 17), dtype=np.int8)
        v[..., 4] = -1
        v[:, 0, ..., 13] = 0
        v[:, 1, ..., 14] = -1
        data = {"votes": v, "passed": np.ones(2, bool)}
        z = p.freeze(data)
        self.assertTrue(z["use"][:, :2].all())
        self.assertFalse(z["use"][:, 2:].any())
        self.assertTrue((z["vote"][:, :2, ..., 0] == -1).all())
        self.assertTrue((z["vote"][:, 2:] == 1).all())
        self.assertTrue((z["vote"][..., 1] == 1).all())
        v[:, 2, ..., 15] = -1
        with self.assertRaises(ValueError):
            p.freeze(data)

    def test_tied(self):
        v = np.zeros((2, 32, 2, 2, 17), np.int8)
        v[..., 3] = -1
        z = p.freeze({"votes": v, "passed": np.ones(2, bool)})
        self.assertTrue(z["use"].all())
        self.assertTrue((z["vote"][..., 4] == -1).all())
        self.assertFalse(z["vote"][..., 1].any())
