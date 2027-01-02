import unittest

import numpy as np
import rtm_repair_spancheck_policy as p


class Inputs(unittest.TestCase):
    def test_target_blind(self):
        data = p.prior.load_data()[-1]
        hidden = np.random.default_rng(7297).normal(size=(128, 2, 5, 13)).astype("f")
        x, part, equal = p.build(data, hidden)
        self.assertTrue(equal.all())
        self.assertFalse(x[..., 7].any())
        idx = data["index"].copy()
        idx[:, 2] = 1 - idx[:, 2]
        z, q, _ = p.build({**data, "index": idx, "receipt": -data["receipt"]}, hidden)
        np.testing.assert_array_equal(x, z)
        np.testing.assert_array_equal(q, -part)

    def test_mask(self):
        r = np.random.default_rng(7297)
        y = r.integers(2, size=(4, 128, 2, 2))
        e = r.random((4, 128, 2)) < 0.5
        x = r.normal(size=(*y.shape, 8))
        x[..., 0] = 1
        b = p.fit(x, y, e)
        self.assertFalse(b[3:7, 3:7].diagonal().any())
        self.assertFalse(b[2:, 7].any())
        with self.assertRaises(ValueError):
            p.fit(x, y, e & False)
        y2 = np.where(e[:, :, None], y, 1 - y)
        np.testing.assert_array_equal(b[7], p.fit(x, y2, e)[7])
